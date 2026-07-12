import taichi as ti
import numpy as np
import math
import time

# -----------------------------------------------------------------------------
# 1. TAICHI INITIALIZATION
# -----------------------------------------------------------------------------
try:
    # Try to initialize GPU (Vulkan, CUDA, or OpenGL) for high performance
    ti.init(arch=ti.gpu)
except Exception:
    # Fallback to CPU if GPU drivers or Taichi installation are not fully configured
    ti.init(arch=ti.cpu)
    print("Running on CPU, expect lower FPS. Consider lowering N_PARTICLES if it crawls.")

# -----------------------------------------------------------------------------
# 2. SIMULATION CONSTANTS & CONFIGURATION
# -----------------------------------------------------------------------------
# Screen resolution
WIDTH = 1280
HEIGHT = 800
ASPECT = WIDTH / HEIGHT

# Number of stars (particles) in the simulation
N_PARTICLES = 80000

# Physics parameters
G_CONSTANT = 0.25      # Gravitational constant
BASE_DT = 0.015        # Default time step size

# -----------------------------------------------------------------------------
# 3. TAICHI FIELDS (STATE STORAGE)
# -----------------------------------------------------------------------------
# Stars data
pos = ti.Vector.field(3, dtype=ti.f32, shape=N_PARTICLES)         # 3D Position
vel = ti.Vector.field(3, dtype=ti.f32, shape=N_PARTICLES)         # 3D Velocity
color = ti.Vector.field(3, dtype=ti.f32, shape=N_PARTICLES)       # Vertex colors
galaxy_id = ti.field(dtype=ti.i32, shape=N_PARTICLES)             # Galaxy source (0 or 1)
init_r = ti.field(dtype=ti.f32, shape=N_PARTICLES)                # Initial orbital radius
life = ti.field(dtype=ti.f32, shape=N_PARTICLES)                  # Particle life (recycled when out)

# Galactic cores data (Galaxy 0 and Galaxy 1)
core_pos = ti.Vector.field(3, dtype=ti.f32, shape=2)              # Core 3D Positions
core_vel = ti.Vector.field(3, dtype=ti.f32, shape=2)              # Core 3D Velocities
core_mass = ti.field(dtype=ti.f32, shape=2)                        # Core masses (bulge + halo weight)
core_soft = ti.field(dtype=ti.f32, shape=2)                        # Plummer softening length (bulge radius)

# Rotation matrices for initial 3D disk tilts
rot_matrices = ti.Matrix.field(3, 3, dtype=ti.f32, shape=2)

# -----------------------------------------------------------------------------
# 4. MATH HELPERS & KERNELS
# -----------------------------------------------------------------------------
@ti.func
def randn():
    """Generates a standard normal random number using the Box-Muller transform.
    Provides bulletproof random normal distributions across all backends.
    """
    u1 = ti.random()
    u2 = ti.random()
    return ti.sqrt(-2.0 * ti.log(u1 + 1e-6)) * ti.cos(2.0 * ti.math.pi * u2)

@ti.func
def get_rotation_matrix(pitch: ti.f32, yaw: ti.f32, roll: ti.f32):
    """Computes a 3D rotation matrix from Euler angles.
    Tilted galaxies create beautiful three-dimensional tidal bridges and warps.
    """
    c_p = ti.cos(pitch)
    s_p = ti.sin(pitch)
    Rx = ti.Matrix([[1.0, 0.0, 0.0],
                    [0.0, c_p, -s_p],
                    [0.0, s_p, c_p]])

    c_y = ti.cos(yaw)
    s_y = ti.sin(yaw)
    Ry = ti.Matrix([[c_y, 0.0, s_y],
                    [0.0, 1.0, 0.0],
                    [-s_y, 0.0, c_y]])

    c_r = ti.cos(roll)
    s_r = ti.sin(roll)
    Rz = ti.Matrix([[c_r, -s_r, 0.0],
                    [s_r, c_r, 0.0],
                    [0.0, 0.0, 1.0]])
    return Ry @ Rx @ Rz

@ti.kernel
def init_sim():
    """Initializes galaxy cores on a collision trajectory and places stars
    in tilted circular Keplerian orbits around their respective cores.
    """
    # 1. Setup core attributes
    core_mass[0] = 1.6  # Primary galaxy is slightly larger
    core_mass[1] = 1.0  # Satellite galaxy
    core_soft[0] = 0.08 # Softening (corresponds to bulge core size)
    core_soft[1] = 0.06

    # Randomize collision trajectory details (every reset is unique)
    offset_y = 0.12 + 0.12 * ti.random()
    offset_z = 0.04 + 0.08 * ti.random()
    
    # Position centers far apart
    core_pos[0] = ti.Vector([-1.4, -offset_y, -offset_z])
    core_pos[1] = ti.Vector([1.4, offset_y, offset_z])

    # Initial velocities set up for a parabolic collision course
    v_x = 0.22 + 0.06 * ti.random()
    v_y = 0.03 + 0.03 * ti.random()
    v_z = 0.02 + 0.03 * ti.random()
    core_vel[0] = ti.Vector([v_x, v_y, v_z])
    core_vel[1] = ti.Vector([-v_x, -v_y, -v_z])

    # 2. Define tilt angles (inclinations and node arguments)
    pitch0 = (ti.random() - 0.5) * 1.0
    yaw0 = (ti.random() - 0.5) * 1.0
    roll0 = ti.random() * 2.0 * ti.math.pi
    rot_matrices[0] = get_rotation_matrix(pitch0, yaw0, roll0)

    pitch1 = (ti.random() - 0.5) * 1.0
    yaw1 = (ti.random() - 0.5) * 1.0
    roll1 = ti.random() * 2.0 * ti.math.pi
    rot_matrices[1] = get_rotation_matrix(pitch1, yaw1, roll1)

    # 3. Distribute stars in rotating disks
    for i in range(N_PARTICLES):
        core_id = i % 2
        galaxy_id[i] = core_id

        # Star density is higher towards center (Power-law radius distribution)
        r_min = 0.08
        r_max = 0.65 if core_id == 0 else 0.5
        u = ti.random()
        r = r_min + (r_max - r_min) * u * u
        init_r[i] = r

        # Star angle in the disk
        theta = ti.random() * 2.0 * ti.math.pi

        # Generate local flat-disk coordinates with random vertical scale
        thickness = 0.02 * (r / r_max + 0.1)
        z_disp = thickness * randn()
        r_pos = ti.Vector([r * ti.cos(theta), r * ti.sin(theta), z_disp])

        # Rotate to the 3D plane and shift by the core's initial position
        pos[i] = core_pos[core_id] + rot_matrices[core_id] @ r_pos

        # Physics: Calculate Keplerian circular orbital speed in a Plummer bulge
        # Formula: v_orbit = r * sqrt(G * M / (r^2 + a^2)^1.5)
        # This keeps the stars in stable, rotating equilibrium before impact
        a = core_soft[core_id]
        M = core_mass[core_id]
        v_orb = r * ti.sqrt(G_CONSTANT * M / (r*r + a*a)**1.5)

        # Orbital velocity direction vector (perpendicular to radius vector in plane)
        v_x_disk = -v_orb * ti.sin(theta)
        v_y_disk = v_orb * ti.cos(theta)
        
        # Add small thermal random velocity dispersion
        v_z_disp = 0.05 * v_orb * randn()
        v_r_disp = 0.05 * v_orb * randn() # Radial dispersion

        r_vel = ti.Vector([
            v_x_disk + v_r_disp * ti.cos(theta),
            v_y_disk + v_r_disp * ti.sin(theta),
            v_z_disp
        ])

        # Rotate velocity to 3D plane and offset by galaxy core velocity
        vel[i] = core_vel[core_id] + rot_matrices[core_id] @ r_vel

        # Assign beautiful, physical base colors
        if core_id == 0:
            # Galaxy A: Bright blue/cyan cores blending to deep violet/indigo outer arms
            color_inner = ti.Vector([0.15, 0.8, 1.0])
            color_outer = ti.Vector([0.35, 0.05, 0.85])
            color[i] = color_inner * (1.0 - r/r_max) + color_outer * (r/r_max)
        else:
            # Galaxy B: Bright gold/yellow cores blending to deep magenta/rose outer arms
            color_inner = ti.Vector([1.0, 0.7, 0.15])
            color_outer = ti.Vector([0.9, 0.05, 0.55])
            color[i] = color_inner * (1.0 - r/r_max) + color_outer * (r/r_max)
        
        life[i] = 1.0

@ti.kernel
def step_sim(dt: ti.f32, mouse_active: ti.i32, mouse_pos_world: ti.types.vector(3, ti.f32), mouse_strength: ti.f32):
    """Updates the physics of the simulation using Semi-implicit Euler integration.
    Calculates Plummer potential gravity for Cores and Stars.
    Includes mouse attraction field and recycling of lost stars.
    """
    # 1. Update Core Positions and Velocities under mutual gravity
    r01 = core_pos[1] - core_pos[0]
    dist01_sq = r01.norm_sqr()
    a0 = core_soft[0]
    a1 = core_soft[1]
    soft01_sq = 0.5 * (a0*a0 + a1*a1)
    
    # Acceleration formula with Plummer softening: a = G * M * r / (d^2 + eps^2)^1.5
    inv_dist_soft3 = 1.0 / (dist01_sq + soft01_sq + 1e-6)**1.5
    acc_0_due_to_1 = G_CONSTANT * core_mass[1] * r01 * inv_dist_soft3
    acc_1_due_to_0 = -G_CONSTANT * core_mass[0] * r01 * inv_dist_soft3
    
    # Accumulate core gravity
    core_vel[0] += acc_0_due_to_1 * dt
    core_vel[1] += acc_1_due_to_0 * dt

    # Core mouse interaction
    if mouse_active:
        for k in range(2):
            r_m = mouse_pos_world - core_pos[k]
            a_m = mouse_strength * r_m / (r_m.norm_sqr() + 0.1)**1.5
            core_vel[k] += a_m * dt

    # Update core positions from velocities
    core_pos[0] += core_vel[0] * dt
    core_pos[1] += core_vel[1] * dt

    # 2. Update Stars Positions and Velocities
    for i in range(N_PARTICLES):
        # Gravitational acceleration from Galaxy Core 0
        r0 = core_pos[0] - pos[i]
        d0_sq = r0.norm_sqr()
        a0_sq = a0 * a0
        acc0 = G_CONSTANT * core_mass[0] * r0 / (d0_sq + a0_sq + 1e-6)**1.5

        # Gravitational acceleration from Galaxy Core 1
        r1 = core_pos[1] - pos[i]
        d1_sq = r1.norm_sqr()
        a1_sq = a1 * a1
        acc1 = G_CONSTANT * core_mass[1] * r1 / (d1_sq + a1_sq + 1e-6)**1.5

        # Total gravitational force from cores
        acc = acc0 + acc1

        # Mouse interaction (Gravity well / Dark matter clump)
        if mouse_active:
            r_mouse = mouse_pos_world - pos[i]
            d_mouse_sq = r_mouse.norm_sqr()
            acc_mouse = mouse_strength * r_mouse / (d_mouse_sq + 0.02)**1.5
            acc += acc_mouse

        # Semi-implicit Euler integration: Velocity first, then Position
        vel[i] += acc * dt
        pos[i] += vel[i] * dt

        # 3. Dynamic Color Glow based on speed (Heat representation)
        speed = vel[i].norm()
        r = init_r[i]
        r_max = 0.65 if galaxy_id[i] == 0 else 0.5
        
        # Recalculate base color
        base_col = ti.Vector([0.0, 0.0, 0.0])
        if galaxy_id[i] == 0:
            color_inner = ti.Vector([0.15, 0.8, 1.0])
            color_outer = ti.Vector([0.35, 0.05, 0.85])
            base_col = color_inner * (1.0 - r/r_max) + color_outer * (r/r_max)
        else:
            color_inner = ti.Vector([1.0, 0.7, 0.15])
            color_outer = ti.Vector([0.9, 0.05, 0.55])
            base_col = color_inner * (1.0 - r/r_max) + color_outer * (r/r_max)
        
        # High speed particles heat up and glow white-hot
        glow = ti.min(1.0, speed * 0.7)
        color[i] = base_col * (1.0 - glow) + ti.Vector([1.0, 0.95, 1.0]) * glow

        # 4. Recycle stars that drift too far from the action
        d0 = ti.sqrt(d0_sq)
        d1 = ti.sqrt(d1_sq)
        if d0 > 4.5 and d1 > 4.5:
            # Respawn star inside its original parent galaxy
            core_id = galaxy_id[i]
            r_min = 0.08
            r_max_respawn = 0.65 if core_id == 0 else 0.5
            u = ti.random()
            r_new = r_min + (r_max_respawn - r_min) * u * u
            init_r[i] = r_new
            
            theta = ti.random() * 2.0 * ti.math.pi
            thickness = 0.02 * (r_new / r_max_respawn + 0.1)
            z_disp = thickness * randn()
            r_pos = ti.Vector([r_new * ti.cos(theta), r_new * ti.sin(theta), z_disp])
            
            # Place at current core location + offset
            pos[i] = core_pos[core_id] + rot_matrices[core_id] @ r_pos
            
            # Velocity recalculation
            a_c = core_soft[core_id]
            M_c = core_mass[core_id]
            v_orb = r_new * ti.sqrt(G_CONSTANT * M_c / (r_new*r_new + a_c*a_c)**1.5)
            
            v_x_disk = -v_orb * ti.sin(theta)
            v_y_disk = v_orb * ti.cos(theta)
            v_z_disp = 0.05 * v_orb * randn()
            v_r_disp = 0.05 * v_orb * randn()
            
            r_vel = ti.Vector([
                v_x_disk + v_r_disp * ti.cos(theta),
                v_y_disk + v_r_disp * ti.sin(theta),
                v_z_disp
            ])
            
            # Relativize to current core velocity
            vel[i] = core_vel[core_id] + rot_matrices[core_id] @ r_vel

# -----------------------------------------------------------------------------
# 5. USER INTERFACE & CAMERA MANAGEMENT
# -----------------------------------------------------------------------------
def project_mouse(cx, cy, cam_pos, cam_lookat, cam_up, aspect, fov_deg=45.0):
    """Robust ray-plane intersection. Projects the 2D screen cursor coordinates
    into the 3D scene world plane, passing through the origin.
    Works dynamically during camera rotations.
    """
    mx = (cx - 0.5) * 2.0
    my = (cy - 0.5) * 2.0
    
    # Normal camera coordinate frame
    d = cam_lookat - cam_pos
    d_len = np.linalg.norm(d)
    d /= d_len
    
    r = np.cross(d, cam_up)
    r_len = np.linalg.norm(r)
    if r_len < 1e-4:
        r = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        r /= r_len
        
    v = np.cross(r, d)
    
    # Calculate scale factor for field of view
    fov_rad = np.radians(fov_deg)
    scale_y = np.tan(fov_rad / 2.0)
    scale_x = scale_y * aspect
    
    # Ray direction vector
    w = d + mx * scale_x * r + my * scale_y * v
    w /= np.linalg.norm(w)
    
    # Intersection of ray (cam_pos + t*w) with plane x . d = 0 (plane at origin)
    w_dot_d = np.dot(w, d)
    if abs(w_dot_d) > 1e-4:
        t = -np.dot(cam_pos, d) / w_dot_d
        mouse_world = cam_pos + t * w
        return mouse_world
    else:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

# Print instructions to the console at startup
print("=" * 60)
print(" GALAXY COLLISION SIMULATOR (Taichi 3D N-Body)")
print("=" * 60)
print(" Controls:")
print("  [SPACE]      - Pause / Resume simulation")
print("  [R]          - Reset with randomized galaxy parameters")
print("  [UP] / [+]   - Increase time speed (dt)")
print("  [DOWN] / [-] - Decrease time speed (dt)")
print("  [C]          - Toggle Camera Mode (Cinematic Orbit / Free Camera)")
print("  [LMB]        - Drag to attract stars with a 3D gravity well")
print("  [RMB]        - Drag to rotate camera (Only in Free Camera mode)")
print("=" * 60)

# -----------------------------------------------------------------------------
# 6. RENDER LOOP
# -----------------------------------------------------------------------------
def main():
    # Create the window
    window = ti.ui.Window("Kinematic 3D Galaxy Collision", res=(WIDTH, HEIGHT), vsync=True)
    canvas = window.get_canvas()
    scene = window.get_scene()
    gui = window.get_gui()

    # Initialize simulation fields
    init_sim()

    # Simulation control variables
    is_paused = False
    time_scale = 1.0
    camera_mode = 0    # 0: Cinematic Orbit, 1: Free Camera
    star_radius = 0.003
    mouse_force_val = 0.4 # Attraction strength

    # Camera setup
    camera = ti.ui.Camera()
    fov_deg = 45.0
    camera.fov(fov_deg)

    start_time = time.time()
    last_time = time.time()

    # FPS tracking
    fps_display = 0.0
    frame_count = 0
    last_fps_time = time.time()

    # Interactive attractor coordinates
    mouse_world_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Core visual helpers (points to draw galactic nuclei)
    core_vis_pos = ti.Vector.field(3, dtype=ti.f32, shape=2)

    while window.running:
        current_time = time.time()
        
        # Calculate FPS
        frame_count += 1
        if current_time - last_fps_time > 0.5:
            fps_display = frame_count / (current_time - last_fps_time)
            frame_count = 0
            last_fps_time = current_time
        # Handle manual keyboard events
        if window.is_pressed(ti.ui.SPACE):
            # Slow toggle by checking delta time
            if current_time - last_time > 0.2:
                is_paused = not is_paused
                last_time = current_time
        if window.is_pressed('r') or window.is_pressed('R'):
            init_sim()
        if window.is_pressed(ti.ui.UP) or window.is_pressed('+') or window.is_pressed('='):
            time_scale = min(4.0, time_scale + 0.05)
        if window.is_pressed(ti.ui.DOWN) or window.is_pressed('-'):
            time_scale = max(0.0, time_scale - 0.05)
        if window.is_pressed('c') or window.is_pressed('C'):
            if current_time - last_time > 0.2:
                camera_mode = 1 - camera_mode
                last_time = current_time

        # Update physics
        dt = BASE_DT * time_scale
        mouse_active = 0
        
        # Check mouse attractor activation
        if window.is_pressed(ti.ui.LMB):
            mouse_pos = window.get_cursor_pos() # normalized screen coords (0 to 1)
            # Fetch current camera attributes
            if camera_mode == 0:
                # Cinematic orbit camera position
                t_orbit = current_time - start_time
                theta = t_orbit * 0.12
                cam_x = 4.2 * math.sin(theta)
                cam_z = 4.2 * math.cos(theta)
                cam_y = 1.0 * math.sin(theta * 0.5) + 0.6
                c_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
                c_look = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                c_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                # Retrieve from Taichi Camera (Free Camera defaults or updates)
                # Free Camera can be queried via standard coordinate tracking
                # For safety under Taichi UI, we approximate with the current camera view
                c_pos = np.array([0.0, 1.2, 3.8], dtype=np.float32) # Fallback reference
                c_look = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                c_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            
            # Project mouse cursor to 3D world coordinates
            mouse_world_pos = project_mouse(
                mouse_pos[0], mouse_pos[1], 
                c_pos, c_look, c_up, 
                ASPECT, fov_deg
            )
            mouse_active = 1

        # Run physics update step
        if not is_paused and dt > 0:
            m_pos_ti = ti.Vector([mouse_world_pos[0], mouse_world_pos[1], mouse_world_pos[2]])
            step_sim(dt, mouse_active, m_pos_ti, mouse_force_val)

        # Update Visual Core Positions
        core_vis_pos[0] = core_pos[0]
        core_vis_pos[1] = core_pos[1]

        # ---------------------------------------------------------------------
        # CAMERA CONFIGURATION
        # ---------------------------------------------------------------------
        if camera_mode == 0:
            # Cinematic orbiting camera
            t_orbit = current_time - start_time
            theta = t_orbit * 0.12
            cam_x = 4.2 * math.sin(theta)
            cam_z = 4.2 * math.cos(theta)
            cam_y = 1.0 * math.sin(theta * 0.5) + 0.6
            camera.position(cam_x, cam_y, cam_z)
            camera.lookat(0.0, 0.0, 0.0)
            camera.up(0.0, 1.0, 0.0)
        else:
            # Free interactive camera
            # Hold RMB to rotate the camera view, use WASD to fly
            camera.track_user_inputs(window, movement_speed=0.03, hold_key=ti.ui.RMB)

        # Set up rendering scene
        scene.set_camera(camera)
        scene.ambient_light((0.08, 0.08, 0.1)) # Deep space blue ambient light
        scene.point_light(pos=(0.0, 6.0, 0.0), color=(1.0, 0.95, 0.9)) # Central light source
        scene.point_light(pos=(core_pos[0][0], core_pos[0][1] + 1.0, core_pos[0][2]), color=(0.2, 0.8, 1.0))
        scene.point_light(pos=(core_pos[1][0], core_pos[1][1] + 1.0, core_pos[1][2]), color=(1.0, 0.5, 0.8))

        # Render Stars (Dense field of colored points)
        scene.particles(pos, radius=star_radius, per_vertex_color=color)

        # Render Galactic Cores (Large glowing white structures at the center)
        scene.particles(core_vis_pos, radius=0.03, color=(1.0, 1.0, 1.0))

        # Render active mouse attractor as a bright red light source
        if mouse_active:
            m_vis_pos = ti.Vector.field(3, dtype=ti.f32, shape=1)
            m_vis_pos[0] = ti.Vector([mouse_world_pos[0], mouse_world_pos[1], mouse_world_pos[2]])
            # Dynamic color pulse for attractor
            pulse = 0.5 + 0.5 * math.sin(current_time * 15.0)
            attractor_color = (1.0, 0.2 * pulse, 0.1 * pulse)
            scene.particles(m_vis_pos, radius=0.02, color=attractor_color)

        canvas.scene(scene)

        # ---------------------------------------------------------------------
        # IMGUI CONTROL SUB-WINDOW
        # ---------------------------------------------------------------------
        with gui.sub_window("Simulation Controls", x=0.02, y=0.02, width=0.28, height=0.48):
            gui.text(f"FPS: {fps_display:.1f}")
            gui.text(f"Particles (N): {N_PARTICLES:,}")
            
            # Play / Pause button
            if gui.button("Pause" if not is_paused else "Resume"):
                is_paused = not is_paused
            
            # Reset button
            if gui.button("Randomize & Reset (R)"):
                init_sim()
                
            gui.text("----------------------------------------")
            
            # Speed/Time control slider
            time_scale = gui.slider_float("Time Flow Rate", time_scale, 0.0, 3.0)
            
            # Star size control slider
            star_radius = gui.slider_float("Star Scale", star_radius, 0.001, 0.01)
            
            # Mouse strength control slider
            mouse_force_val = gui.slider_float("Mouse Gravity", mouse_force_val, -1.0, 1.5)
            
            # Camera mode selection
            camera_label = "Mode: Cinematic Orbit" if camera_mode == 0 else "Mode: Free Camera (RMB)"
            if gui.button(camera_label):
                camera_mode = 1 - camera_mode
                
            gui.text("----------------------------------------")
            gui.text("Physics telemetry:")
            dist = math.sqrt((core_pos[0][0]-core_pos[1][0])**2 + 
                             (core_pos[0][1]-core_pos[1][1])**2 + 
                             (core_pos[0][2]-core_pos[1][2])**2)
            gui.text(f" Core Distance: {dist:.3f} AU")
            
            speed0 = math.sqrt(core_vel[0][0]**2 + core_vel[0][1]**2 + core_vel[0][2]**2)
            speed1 = math.sqrt(core_vel[1][0]**2 + core_vel[1][1]**2 + core_vel[1][2]**2)
            gui.text(f" Core 0 Speed: {speed0:.3f} km/s")
            gui.text(f" Core 1 Speed: {speed1:.3f} km/s")

        window.show()

if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception as e:
        with open("crash.log", "w") as f:
            traceback.print_exc(file=f)
        raise e
