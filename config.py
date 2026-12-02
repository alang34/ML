from pathlib import Path

class params:
    SCRIPT_DIR = Path(__file__).resolve().parent
    WALL_STL = SCRIPT_DIR / "newData/5-1-Ogive-Nosecone.stl"
    CASE_FILES = [
        {
            "path": SCRIPT_DIR / "newData/Run_E/fluid_cell_centers.csv",
            "wall_path": SCRIPT_DIR / "newData/Run_E/wall_face_fields.csv",
            "wall_stl": WALL_STL,
            "stl_scale": 0.0254,
            "time": "2000",
            "u_ref": 33.274,
            "l_ref": 3.83,
            "cross_ref": 10.0,
            "rho_ref": 0.8301,
            "a_ref": 0.0237645964,
            "case_id": "ogive_run_e",
            "wake_start_x": 3.76602,
            "wake_center_y": 0.0,
        },
        {
            "path": SCRIPT_DIR / "newData/Run_D/fluid_cell_centers.csv",
            "wall_path": SCRIPT_DIR / "newData/Run_D/wall_face_fields.csv",
            "wall_stl": WALL_STL,
            "stl_scale": 0.0254,
            "time": "1000",
            "u_ref": 82.601,
            "l_ref": 3.83,
            "cross_ref": 10.0,
            "rho_ref": 0.8499,
            "a_ref": 0.0237645964,
            "case_id": "ogive_run_d",
            "wake_start_x": 3.76602,
            "wake_center_y": 0.0,
        },
    ]

    EPOCHS = 500000

    LR = 1e-4
    LR_DECAY_HALF_LIFE = 5000
    LR_MIN = 1e-5
    PDE_MAX_GRAD_RATIO = 0.3
    PDE_GRADIENT_EVERY = 50
    PHYSICS_START_EPOCH = 100_000
    PDE_WEIGHT_HALF_LIFE = 25
    PDE_LAMBDA_MAX_GROWTH_FACTOR = 2.0
    BOUNDARY_LOSS_WEIGHT = 1.0
    BOUNDARY_POINTS_PER_GROUP = 256
    WALL_NORMAL_LOSS_WEIGHT = 2.0
    WALL_TANGENTIAL_LOSS_WEIGHT = 1.0
    WALL_PRESSURE_WEIGHT = 1.0
    WALL_PRESSURE_SAMPLES_PER_CASE = 256
    FORCE_SAMPLES_PER_CASE = 256
    FORCE_DIAGNOSTICS_EVERY = 50

    TRAINING_CYLINDER = (-1.0, 7.5, 0.75)
    N_TRAIN_POINTS = 25000
    N_NEAR_WALL_TRAIN_POINTS = 5000
    N_VAL_POINTS = 50000
    VALIDATION_BATCHES = 50
    SUPERVISED_SAMPLING_FIELD_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
    SUPERVISED_PERSISTENT_WAKE_FRACTION = 0.025
    SUPERVISED_NEAR_BODY_DISTANCE = 0.10
    SUPERVISED_WAKE_DEFICIT = 0.05
    VORTICITY_LOSS_WEIGHT = 0.0
    VORTICITY_POINTS_PER_CASE = 64
    LOSS_GRADIENT_DIAGNOSTIC_EVERY = 250

    # Set to None to use the face-quadrature momentum loss.
    CFD_STENCIL_DIR = SCRIPT_DIR / "newData"
    N_COLLOCATION = 960
    COLLOCATION_CELLS_PER_CASE = 4096
    COLLOCATION_REGION_QUOTAS = {
        "fin_within_1mm": 60,
        "fin_1mm_to_10cm": 144,
        "near_body": 44,
        "wake_core": 24,
        "outer": 208,
    }

    INPUT_VECTOR = 4
    OUTPUT_VECTOR = 4
    HIDDEN_LAYERS = 8
    HIDDEN_WIDTH = 128
    SPATIAL_FOURIER_FREQUENCIES = (1.0, 2.0, 4.0, 8.0)
    STREAMWISE_FOURIER_FREQUENCIES = ()

    COLLOCATION_REFRESH_EVERY = 200
    INACTIVE_PDE_LOG_EVERY = 100
    SUPERVISED_REFRESH_EVERY = 10
    SUPERVISED_BATCHES = 50

    STRATIFIED_SAMPLING = True

    SEED = 0
    PRINT_EVERY = 1
    FINITE_CHECK_EVERY = 50
    PLOT_EVERY = 50
    VALIDATION_EVERY = 50
    SUPERVISED_PLOT_EVERY = 500
    SUPERVISED_PRINT_EVERY = 10

    CHECKPOINT_SAVE_EVERY = 100
    CHECKPOINT_DIR = "checkpoints/ogive_supervised_100k"
    AUTO_RESUME = True

    COLUMN_MAP = {
        "Points_0": "x",
        "Points_1": "y",
        "Points_2": "z",
        "U_0": "u",
        "U_1": "v",
        "U_2": "w",
        "p": "p",
        "nut": "nut",
        "k": "k"
    }
