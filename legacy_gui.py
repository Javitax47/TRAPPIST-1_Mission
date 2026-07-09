# -*- coding: utf-8 -*-
"""
Interstellar Travel Simulation - VISUAL INTERFACE (Parts 1-8 Combined/Updated)
Imports and Core Logic/Constants Setup.

This script provides a Tkinter-based visual interface for configuring
and visualizing an interstellar travel simulation. Incorporates progress bar,
animation speed control, and thread-safe GUI updates.
"""

# --- Standard Library Imports ---
import tkinter as tk
from tkinter import ttk, scrolledtext, Canvas, PhotoImage, messagebox
import numpy as np
import time
import sys
import math
import traceback
import warnings
import threading
import queue 
import legacy

# --- Shared configuration ---
from config import (  # noqa: E402
    MissionConfig,
    MAXITER,
    POPSIZE,
    TOL_DE,
    MUTATION,
    RECOMBINATION,
    STRATEGY,
    WORKERS,
)

# --- Third-Party Library Imports ---
# Required: numpy, scipy, matplotlib
# Optional: Pillow (for image icons) -> pip install Pillow
try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Info: Pillow library not found. Image icons will not be loaded.")

try:
    import matplotlib.pyplot as plt
    from scipy.optimize import differential_evolution, root_scalar, minimize_scalar
    from scipy.integrate import solve_ivp
    SCIPY_MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"ERROR: Missing required libraries (SciPy/Matplotlib). {e}")
    print("Please install them: pip install scipy matplotlib numpy")
    SCIPY_MATPLOTLIB_AVAILABLE = False
    # Allow GUI to load but disable simulation/plotting if libraries are missing

# --- Import Core Simulation Logic ---
# Assumes the original script is saved as 'legacy.py'
# in the same directory.
try:
    from legacy import (
        # --- Constants ---
        D_TRAPPIST, V_E, ACCEL, M_PAYLOAD, M_STRUCTURE, M_BASE, RHO_ISM,
        RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE, SHIELD_SAFETY_FACTOR,
        MAX_M_SHIELD, MIN_M_SHIELD_REMAINING, C_D_MAG, B_COIL_MAX,
        LINEAR_DENSITY, R_COIL_MAX_PHYSICAL, MU_0, V_F_BRAKING, MAX_M_FUEL,
        MAX_M_MAGSAIL_OVERALL, MAX_FUEL_BRAKE_FRACTION, SECS_PER_YEAR, C_LIGHT,
        COST_PER_KG_LAUNCH_USD, COST_PER_KG_PAYLOAD_USD, COST_PER_KG_STRUCTURE_USD,
        COST_PER_KG_SHIELD_USD, COST_PER_KG_MAGSAIL_USD, COST_PER_KG_FUEL_USD,
        COST_RD_INFRASTRUCTURE_TRILLIONS_USD,
        MAX_M_MAGSAIL_OPTIMIZATION, # Assuming this is calculated in the core script init

        # --- Core Functions ---
        calculate_total_time,      # Objective function for optimization
        generate_plot_data,        # Generates time-series data for plots/animation
        create_plots,              # Creates the final Matplotlib plots
        ode_system_ablation,       # The ODE system definition
        calculate_magsail_area,    # Helper function
        solve_v_max,               # Helper function
        calculate_final_braking_phase # Core braking simulation
        # Add any other functions required by the GUI's internal calculations
    )
    # --- Recalculate dynamic bounds if necessary ---
    try:
        MAX_M_MAGSAIL_GEOM = 2 * np.pi * R_COIL_MAX_PHYSICAL * LINEAR_DENSITY
        _MAX_M_MAGSAIL_OPTIMIZATION_GUI = min(MAX_M_MAGSAIL_OVERALL, MAX_M_MAGSAIL_GEOM)
        _MAX_M_MAGSAIL_OPTIMIZATION_GUI = max(100.0, _MAX_M_MAGSAIL_OPTIMIZATION_GUI)
        # Define bounds locally for the GUI's use, based on imported constants
        GUI_BOUNDS = [
             (1e5, MAX_M_FUEL),                       # Total Fuel Mass (kg)
             (100, _MAX_M_MAGSAIL_OPTIMIZATION_GUI), # Magsail Mass (kg)
             (0.0, MAX_FUEL_BRAKE_FRACTION),         # Braking Fuel Fraction
        ]
        print(f"GUI using Max Magsail Opt Bound: {_MAX_M_MAGSAIL_OPTIMIZATION_GUI:.2e} kg")
    except Exception as e_bounds:
        print(f"ERROR calculating GUI bounds: {e_bounds}. Using potentially stale bounds from core.")
        from legacy import bounds as GUI_BOUNDS # Use with caution

    CORE_LOGIC_IMPORTED = True
    print("Core simulation logic and constants imported successfully.")

except ImportError as e:
    print(f"ERROR: Could not import core simulation logic from 'legacy.py'.")
    print(f"Import Error: {e}")
    print("Please ensure the file exists and contains the necessary constants/functions.")
    CORE_LOGIC_IMPORTED = False
    # Define dummy placeholders so the GUI class can be defined
    SECS_PER_YEAR = 31557600.0
    C_LIGHT = 299792458.0
    D_TRAPPIST = 3.749e17
    MIN_M_SHIELD_REMAINING = 1.0
    SHIELD_SAFETY_FACTOR = 1.5
    MAX_M_FUEL = 3e8
    ACCEL = 0.1 * 9.81 # Dummy accel
    V_E = 0.1 * C_LIGHT # Dummy exhaust velocity
    M_BASE = 2e6
    M_PAYLOAD = 1e5
    M_STRUCTURE = 1e6
    RHO_IMPACTORS=1e-15
    A_SHIELD=10000.0
    ETA_ABLATIVE=5e7
    MAX_M_SHIELD=1e10
    V_F_BRAKING = 10000.0
    MAX_FUEL_BRAKE_FRACTION = 0.95
    RHO_ISM = 1e-21
    B_COIL_MAX = 10.0
    LINEAR_DENSITY = 0.1
    MU_0 = 4 * np.pi * 1e-7
    C_D_MAG = 1.0


    # Define dummy bounds
    GUI_BOUNDS = [(1e5, 3e8), (100, 5e7), (0.0, 0.95)]
    # Dummy functions needed
    def calculate_total_time(*args): return np.inf
    def generate_plot_data(*args): return None
    def create_plots(*args): print("Plotting unavailable (core logic missing)")
    def calculate_magsail_area(*args): return 0
    def solve_v_max(*args): return C_LIGHT * 0.1
    def calculate_final_braking_phase(*args): return {"success": False, "message": "Core logic missing"}


except Exception as e:
    print(f"ERROR: An unexpected error occurred during import: {e}")
    traceback.print_exc()
    CORE_LOGIC_IMPORTED = False
    # Define dummy placeholders
    SECS_PER_YEAR = 31557600.0
    C_LIGHT = 299792458.0
    D_TRAPPIST = 3.749e17
    MIN_M_SHIELD_REMAINING = 1.0
    SHIELD_SAFETY_FACTOR = 1.5
    MAX_M_FUEL = 3e8
    ACCEL = 0.1 * 9.81
    V_E = 0.1 * C_LIGHT
    M_BASE = 2e6
    M_PAYLOAD = 1e5
    M_STRUCTURE = 1e6
    RHO_IMPACTORS=1e-15
    A_SHIELD=10000.0
    ETA_ABLATIVE=5e7
    MAX_M_SHIELD=1e10
    V_F_BRAKING = 10000.0
    MAX_FUEL_BRAKE_FRACTION = 0.95
    RHO_ISM = 1e-21
    B_COIL_MAX = 10.0
    LINEAR_DENSITY = 0.1
    MU_0 = 4 * np.pi * 1e-7
    C_D_MAG = 1.0
    GUI_BOUNDS = [(1e5, 3e8), (100, 5e7), (0.0, 0.95)]
    def calculate_total_time(*args): return np.inf
    def generate_plot_data(*args): return None
    def create_plots(*args): print("Plotting unavailable (core logic missing)")
    def calculate_magsail_area(*args): return 0
    def solve_v_max(*args): return C_LIGHT * 0.1
    def calculate_final_braking_phase(*args): return {"success": False, "message": "Core logic missing"}


# --- Constants for GUI Calculations ---
TARGET_DIST_LY = D_TRAPPIST / (C_LIGHT * SECS_PER_YEAR) if CORE_LOGIC_IMPORTED else 40.0
MIN_SHIELD_KTONNES = MIN_M_SHIELD_REMAINING / 1e6

# Check if required libraries were imported successfully
if not SCIPY_MATPLOTLIB_AVAILABLE:
      messagebox.showerror("Missing Libraries", "SciPy and/or Matplotlib not found.\nPlease install them to run the simulation:\npip install scipy matplotlib numpy")
      # sys.exit(1) # Optionally exit


# --- Main GUI Application Class ---
class SimulationApp(tk.Tk):
    """Main application class for the Interstellar Simulation GUI."""

    # =============================================
    #           INITIALIZATION & SETUP
    # =============================================
    def __init__(self):
        """Initialize the main application window and variables."""
        super().__init__()
        self.title("Interstellar Travel Simulation to TRAPPIST-1")
        self.minsize(1200, 800)
        self.center_window(1300, 850)

        # --- Style ---
        self.style = ttk.Style(self)
        available_themes = self.style.theme_names()
        preferred_themes = ['clam', 'alt', 'vista', 'xpnative', 'default']
        for theme in preferred_themes:
            if theme in available_themes:
                try:
                    self.style.theme_use(theme)
                    print(f"Using theme: {theme}")
                    break
                except tk.TclError:
                    continue

        # --- Simulation State Variables ---
        self.mission_mode = tk.StringVar(value="1")
        self.use_magsail = tk.BooleanVar(value=True)
        _initial_shield_factor = SHIELD_SAFETY_FACTOR if CORE_LOGIC_IMPORTED else 1.5
        _initial_max_fuel_kton = MAX_M_FUEL / 1e6 if CORE_LOGIC_IMPORTED else 300.0
        self.shield_safety_factor = tk.DoubleVar(value=_initial_shield_factor)
        self.max_fuel_kton = tk.DoubleVar(value=_initial_max_fuel_kton)
        self.return_payload = tk.BooleanVar(value=True)   # NEW: configurable in GUI

        self.simulation_running = False
        self.simulation_complete = False  # True after a successful run
        self.plot_data = None
        self.optimal_params = None
        self.sim_results_summary = None
        self.constants_for_plot = None
        self.core_logic_error = not CORE_LOGIC_IMPORTED
        self.sim_results_summary_data = None

        # --- Animation Variables ---
        self.animation_steps = 250
        self.current_step = 0
        self.animation_speed_var = tk.IntVar(value=40) # Variable for slider
        self.anim_job = None
        self.spaceship_item = None
        self.current_leg = 'outbound'
        self.canvas_width = 1
        self.canvas_height = 1
        self.path_start_x = 50
        self.path_end_x = 1150

        # --- Progress Bar ---
        self.progress_bar = None # Placeholder for progress bar widget

        # --- Icon Storage ---
        self.icons = {}

        # --- Build the GUI ---
        self.create_widgets()

        # --- Load Icons (Optional) ---
        self.load_icons()

        # --- Check Core Logic Status ---
        if self.core_logic_error:
            messagebox.showerror("Import Error", "Core simulation logic failed to import.\nSimulation features will be disabled.")
            if hasattr(self, 'run_button'):
                 self.run_button.config(state=tk.DISABLED)
            if hasattr(self, 'status_label'):
                 self.set_status("Error: Core Logic Missing")


    def center_window(self, width=1300, height=850):
        """Center the main window on the screen."""
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        x = (screen_width // 2) - (width // 2)
        y = (screen_height // 2) - (height // 2)
        self.geometry(f'{width}x{height}+{x}+{y}')


    def load_icons(self):
        """Load image icons if Pillow is available (Optional)."""
        if PIL_AVAILABLE:
            try:
                # Placeholder paths - replace with your actual icon files
                # img_rocket = Image.open("icons/rocket_icon.png").resize((24, 24), Image.Resampling.LANCZOS)
                # self.icons['rocket'] = ImageTk.PhotoImage(img_rocket)
                # ... add other icons here ...
                print("Info: Icon loading placeholder executed (requires actual image files).")
                pass # Keep icons optional unless files are provided
            except FileNotFoundError:
                 print("Info: Icon files not found in expected location (e.g., './icons/'). Skipping icon loading.")
                 self.icons = {}
            except Exception as e:
                 print(f"Warning: Could not load icons - {e}")
                 self.icons = {}
        else:
            self.icons = {}


    # =============================================
    #           GUI WIDGET CREATION
    # =============================================
    def create_widgets(self):
        """Create and layout all the main GUI widgets."""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        main_frame = ttk.Frame(self, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")

        main_frame.columnconfigure(0, weight=0) # Config panel (fixed width)
        main_frame.columnconfigure(1, weight=1) # Right panel (expands)
        main_frame.rowconfigure(0, weight=1)    # Both panels expand vertically

        # --- Left Frame: Configuration ---
        config_frame_container = ttk.Frame(main_frame)
        config_frame_container.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        config_frame_container.rowconfigure(0, weight=1)
        config_frame_container.columnconfigure(0, weight=1)
        self._setup_config_ui(config_frame_container)

        # --- Right Frame: Animation and Results ---
        right_frame = ttk.Frame(main_frame)
        right_frame.grid(row=0, column=1, sticky="nsew")
        right_frame.rowconfigure(0, weight=2) # Canvas frame gets more space
        right_frame.rowconfigure(1, weight=0) # Parameter frame fixed height
        right_frame.rowconfigure(2, weight=1) # Results/Controls frame expands
        right_frame.columnconfigure(0, weight=1)

        self._setup_animation_ui(right_frame)
        self._setup_controls_results_ui(right_frame)

        self.update_config_visuals() # Initial update


    def _setup_config_ui(self, parent_frame):
        """Create widgets for the configuration panel (left side)."""
        parent_frame.rowconfigure(0, weight=1)
        parent_frame.columnconfigure(0, weight=1)

        config_frame = ttk.LabelFrame(parent_frame, text="Configuration", padding="10")
        config_frame.grid(row=0, column=0, sticky="nsew")

        config_frame.columnconfigure(0, weight=1) # Allow internal elements to fill width

        # --- Mission Type ---
        ttk.Label(config_frame, text="Mission Type:").pack(anchor=tk.W, pady=(0, 2), fill=tk.X)
        ttk.Radiobutton(config_frame, text="One-Way", variable=self.mission_mode, value="1", command=self.update_config_visuals).pack(anchor=tk.W)
        ttk.Radiobutton(config_frame, text="Round Trip", variable=self.mission_mode, value="2", command=self.update_config_visuals).pack(anchor=tk.W)
        ttk.Separator(config_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        # --- Magsail Option ---
        ttk.Checkbutton(config_frame, text="Use Magnetic Sail (Magsail)", variable=self.use_magsail, onvalue=True, offvalue=False, command=self.update_config_visuals).pack(anchor=tk.W, pady=(5, 0), fill=tk.X)
        self.magsail_indicator_label = ttk.Label(config_frame, text="", font=('TkDefaultFont', 9, 'italic'))
        self.magsail_indicator_label.pack(anchor=tk.W, padx=20, pady=(0,5))
        ttk.Separator(config_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        # --- Return payload option (only enabled for round-trip mode) ---
        self.return_payload_check = ttk.Checkbutton(
            config_frame, text="Return payload (vs. structure only)",
            variable=self.return_payload, onvalue=True, offvalue=False,
            command=self.update_config_visuals,
        )
        self.return_payload_check.pack(anchor=tk.W, pady=(5, 0), fill=tk.X)

        # --- Numerical Inputs ---
        shield_frame = ttk.Frame(config_frame)
        shield_frame.pack(fill=tk.X, pady=5)
        shield_frame.columnconfigure(1, weight=1)
        ttk.Label(shield_frame, text="Shield Safety Factor:").grid(row=0, column=0, sticky='w', padx=(0, 5))
        self.shield_spinbox = ttk.Spinbox(shield_frame, from_=1.0, to=10.0, increment=0.1, textvariable=self.shield_safety_factor, width=8, format="%.1f")
        self.shield_spinbox.grid(row=0, column=1, sticky='e')

        fuel_frame = ttk.Frame(config_frame)
        fuel_frame.pack(fill=tk.X, pady=5)
        fuel_frame.columnconfigure(1, weight=1)
        ttk.Label(fuel_frame, text="Max Fuel per Leg (kTon):").grid(row=0, column=0, sticky='w', padx=(0, 5))
        min_fuel_kton = GUI_BOUNDS[0][0] / 1e6 if GUI_BOUNDS else 100.0
        max_fuel_kton = GUI_BOUNDS[0][1] / 1e6 if GUI_BOUNDS else 1000.0
        self.fuel_spinbox = ttk.Spinbox(fuel_frame, from_=min_fuel_kton, to=max_fuel_kton, increment=10.0, textvariable=self.max_fuel_kton, width=9, format="%.0f")
        self.fuel_spinbox.grid(row=0, column=1, sticky='e')
        ttk.Separator(config_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)

        # --- Action Button ---
        self.run_button = ttk.Button(config_frame, text="Execute Simulation", command=self.start_simulation_thread)
        if self.core_logic_error: self.run_button.config(state=tk.DISABLED)
        self.run_button.pack(pady=10, fill=tk.X, ipady=4)

        # --- Status Label and Progress Bar (at the bottom) ---
        self.status_label = ttk.Label(config_frame, text="Status: Ready", relief=tk.SUNKEN, anchor=tk.W, padding=(5, 2))
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0), ipady=2)

        self.progress_bar = ttk.Progressbar(config_frame, orient=tk.HORIZONTAL,
                                            length=200, mode='indeterminate')
        self.progress_bar.pack(side=tk.BOTTOM, fill=tk.X, before=self.status_label, pady=(5, 5)) # Place before status
        self.progress_bar.pack_forget() # Initially hidden


    def _setup_animation_ui(self, parent_frame):
        """Create the animation canvas and parameter display area."""
        # Top Right: Animation Canvas
        canvas_frame = ttk.Frame(parent_frame, relief=tk.SUNKEN, borderwidth=1)
        canvas_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 5))
        self.canvas = Canvas(canvas_frame, bg='#101030', height=350, width=800)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Middle Right: Parameter Display Frame
        param_frame = ttk.LabelFrame(parent_frame, text="Real-Time Parameters", padding="10")
        param_frame.grid(row=1, column=0, sticky="ew", pady=5)
        # param_frame.columnconfigure(1, weight=1) # Let labels manage size via grid sticky='ew'
        self.create_parameter_labels(param_frame)


    def _on_canvas_resize(self, event):
        """Handle canvas resize events to redraw static elements."""
        self.init_canvas()


    def init_canvas(self):
        """Draw (or redraw) static elements on the canvas."""
        self.canvas.delete("all")
        self.canvas.update_idletasks()
        self.canvas_width = self.canvas.winfo_width()
        self.canvas_height = self.canvas.winfo_height()

        if self.canvas_width <= 1 or self.canvas_height <= 1: return

        margin = 50
        max_radius = 20
        min_radius = 10
        earth_radius = max(min_radius, min(max_radius, self.canvas_height * 0.06))
        trappist_radius = max(min_radius - 5, min(max_radius - 5, self.canvas_height * 0.04))

        earth_x = margin
        earth_y = self.canvas_height // 2
        self.canvas.create_oval(earth_x - earth_radius, earth_y - earth_radius,
                                earth_x + earth_radius, earth_y + earth_radius,
                                fill='deep sky blue', outline='white', width=1.5, tags=('static', 'earth'))
        self.canvas.create_text(earth_x, earth_y + earth_radius + 10, text="Earth", fill="white", anchor=tk.CENTER, tags='static')

        trappist_x = self.canvas_width - margin
        trappist_y = self.canvas_height // 2
        self.canvas.create_oval(trappist_x - trappist_radius, trappist_y - trappist_radius,
                                trappist_x + trappist_radius, trappist_y + trappist_radius,
                                fill='red3', outline='orange', width=1.5, tags=('static', 'trappist'))
        self.canvas.create_text(trappist_x, trappist_y + trappist_radius + 10, text="TRAPPIST-1", fill="white", anchor=tk.CENTER, tags='static')

        self.path_start_x = earth_x + earth_radius
        self.path_end_x = trappist_x - trappist_radius
        path_y = self.canvas_height // 2

        self.canvas.create_line(self.path_start_x, path_y, self.path_end_x, path_y, fill="gray40", dash=(3, 3), tags=('static', 'path'))

        # Create spaceship item (initially hidden)
        ss_height = max(8, int(self.canvas_height * 0.04))
        ss_width = ss_height * 1.8
        ship_points = [
             self.path_start_x + ss_height*0.2, path_y,
             self.path_start_x - ss_width, path_y - ss_height,
             self.path_start_x - ss_width*0.7, path_y,
             self.path_start_x - ss_width, path_y + ss_height,
        ]
        self.spaceship_item = self.canvas.create_polygon(
             *ship_points, fill="cyan", outline="white", tags="spaceship", state=tk.HIDDEN
        )
        # Ensure canvas drawing is complete before trying to lift
        self.canvas.update_idletasks()
        try:
            self.canvas.lift(self.spaceship_item)
        except tk.TclError:
            print("Warning: Could not lift spaceship item during init.")


    def create_parameter_labels(self, parent_frame):
        """Create labels for displaying real-time parameters."""
        self.param_vars = {
            "time": tk.StringVar(value="--"), "distance": tk.StringVar(value="--"),
            "velocity": tk.StringVar(value="--"), "mass": tk.StringVar(value="--"),
            "shield": tk.StringVar(value="--"), "phase": tk.StringVar(value="--"),
            "cost_hw": tk.StringVar(value="--"), "cost_total": tk.StringVar(value="--"),
        }
        labels_texts = [
            "Time (Years):", "Distance (ly):", "Velocity (%c):",
            "Total Mass (kTon):", "Shield Mass (kTon):", "Current Phase:",
            "Cost HW+Launch (B$):", "Cost Total (T$):",
        ]
        keys = ["time", "distance", "velocity", "mass", "shield", "phase",
                "cost_hw", "cost_total"]

        # Configure grid columns for even spacing
        parent_frame.columnconfigure(0, weight=1)
        parent_frame.columnconfigure(1, weight=2)
        parent_frame.columnconfigure(2, weight=1)
        parent_frame.columnconfigure(3, weight=2)

        row_idx = 0
        col_idx = 0
        for i, key in enumerate(keys):
            ttk.Label(parent_frame, text=labels_texts[i], anchor='w').grid(
                row=row_idx, column=col_idx, sticky='w', padx=2, pady=1)
            ttk.Label(parent_frame, textvariable=self.param_vars[key], anchor='e',
                      relief=tk.SUNKEN, width=12).grid(
                row=row_idx, column=col_idx + 1, sticky='ew', padx=2, pady=1)
            col_idx += 2
            if col_idx >= 4:
                row_idx += 1
                col_idx = 0


    def _setup_controls_results_ui(self, parent_frame):
        """Create the results text area and plot/speed controls."""
        results_controls_frame = ttk.Frame(parent_frame)
        results_controls_frame.grid(row=2, column=0, sticky="nsew", pady=(5,0))
        results_controls_frame.columnconfigure(0, weight=1) # Text area expands
        results_controls_frame.columnconfigure(1, weight=0) # Controls fixed size
        results_controls_frame.rowconfigure(0, weight=1)

        # Results Text Area Frame
        results_frame = ttk.LabelFrame(results_controls_frame, text="Final Results Summary", padding="5")
        results_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        results_frame.rowconfigure(0, weight=1)
        results_frame.columnconfigure(0, weight=1)
        self.results_text = scrolledtext.ScrolledText(results_frame, wrap=tk.WORD, height=8, state=tk.DISABLED, relief=tk.FLAT, bd=0) # Flat border
        self.results_text.grid(row=0, column=0, sticky="nsew")

        # --- Right Column Frame for Buttons and Controls ---
        controls_col_frame = ttk.Frame(results_controls_frame)
        controls_col_frame.grid(row=0, column=1, sticky="ns", padx=(5,0))

        # Plot Button
        self.plot_button = ttk.Button(controls_col_frame, text="Show Detailed\nPlots", command=self.show_matplotlib_plots, state=tk.DISABLED)
        if not SCIPY_MATPLOTLIB_AVAILABLE:
             self.plot_button.config(state=tk.DISABLED)
        self.plot_button.pack(side=tk.TOP, pady=(0,15), ipady=4, fill=tk.X)

        # --- Animation Controls ---
        anim_frame = ttk.LabelFrame(controls_col_frame, text="Animation", padding="5")
        anim_frame.pack(side=tk.TOP, pady=(0, 10), fill=tk.X)

        btn_frame = ttk.Frame(anim_frame)
        btn_frame.pack(fill=tk.X)

        self.play_button = ttk.Button(btn_frame, text="▶ Play", command=self.toggle_animation,
                                      width=8, state=tk.DISABLED)
        self.play_button.pack(side=tk.LEFT, padx=(0, 2))

        self.reset_button = ttk.Button(btn_frame, text="⟲ Reset", command=self.reset_animation,
                                       width=8, state=tk.DISABLED)
        self.reset_button.pack(side=tk.LEFT, padx=(2, 0))

        # Speed slider
        ttk.Label(anim_frame, text="Speed (ms delay):").pack(side=tk.TOP, anchor=tk.W, pady=(5, 0))
        self.speed_slider = ttk.Scale(anim_frame, from_=10, to=200,
                                     orient=tk.HORIZONTAL, variable=self.animation_speed_var,
                                     length=100, state=tk.DISABLED)
        self.speed_slider.pack(side=tk.TOP, fill=tk.X)


    def update_config_visuals(self):
        """Update visual indicators based on current configuration."""
        if self.use_magsail.get():
            self.magsail_indicator_label.config(text="(Magsail Enabled)")
        else:
            self.magsail_indicator_label.config(text="(Magsail Disabled)")

        # The "return payload" option only makes sense for round-trip missions.
        if self.mission_mode.get() == "2":
            self.return_payload_check.config(state=tk.NORMAL)
        else:
            self.return_payload_check.config(state=tk.DISABLED)


    def set_status(self, message):
        """Update the status label text safely."""
        if hasattr(self, 'status_label'):
            self.status_label.config(text=f"Status: {message}")
        self.update_idletasks() # Use sparingly

    def _update_control_states(self):
        """Enable or disable UI controls based on simulation state.
        Before a successful run: plot/animation controls are disabled.
        After a successful run: all controls become available.
        """
        if self.simulation_complete and self.plot_data and self.sim_results_summary_data:
            # Everything ran successfully — enable controls
            play_state = tk.NORMAL
            reset_state = tk.NORMAL
            slider_state = tk.NORMAL
            plot_state = tk.NORMAL if SCIPY_MATPLOTLIB_AVAILABLE else tk.DISABLED
        else:
            # No data yet — disable controls
            play_state = tk.DISABLED
            reset_state = tk.DISABLED
            slider_state = tk.DISABLED
            plot_state = tk.DISABLED

        self.play_button.config(state=play_state)
        self.reset_button.config(state=reset_state)
        self.speed_slider.config(state=slider_state)
        self.plot_button.config(state=plot_state)


    # =============================================
    #      SIMULATION EXECUTION & THREADING
    # =============================================
    def start_simulation_thread(self):
        """
        Reads configuration, prepares, starts the core simulation logic
        in a separate thread, manages the progress bar, and sets the global SF.
        """
        if self.simulation_running:
            print("Warning: Simulation is already running.")
            messagebox.showwarning("Simulation Running", "A simulation is already in progress.")
            return

        if self.core_logic_error:
            messagebox.showerror("Error", "Cannot run simulation: Core logic failed to import.")
            return

        self.simulation_running = True # Set running flag early
        self.run_button.config(state=tk.DISABLED)
        self.plot_button.config(state=tk.DISABLED)

        # --- Clear previous results and reset state ---
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert(tk.END, "Starting new simulation run...\n")
        self.results_text.see(tk.END) # Scroll to bottom
        self.results_text.config(state=tk.DISABLED)
        if self.spaceship_item: # Check if canvas item exists
            try:
                self.canvas.itemconfigure(self.spaceship_item, state=tk.HIDDEN) # Ensure spaceship is hidden
            except tk.TclError: pass # Ignore if item deleted already
        if self.anim_job: self.after_cancel(self.anim_job); self.anim_job = None
        self.current_step = 0; self.plot_data = None; self.optimal_params = None;
        self.sim_results_summary = None; self.constants_for_plot = None; self.current_leg = 'outbound'
        self.sim_results_summary_data = None # Reset detailed results storage

        # --- Start Progress Bar ---
        if self.progress_bar:
             # Ensure correct placement relative to status label if using pack
             self.progress_bar.pack(side=tk.BOTTOM, fill=tk.X, before=self.status_label, pady=(5, 5)) # Place before status
             self.progress_bar.start(15) # Start indeterminate animation (e.g., update every 15ms)

        self.set_status("Configuring...") # Update status briefly

        # --- Get configuration values from GUI ---
        try:
            self.selected_mission_mode = self.mission_mode.get()
            self.selected_use_magsail = self.use_magsail.get()
            self.selected_return_payload = self.return_payload.get()
            self.selected_shield_factor = float(self.shield_spinbox.get())
            self.selected_max_fuel_kton = float(self.fuel_spinbox.get())
            if self.selected_shield_factor < 1.0: raise ValueError("Shield Factor must be >= 1.0.")
            self.selected_max_fuel_kg = self.selected_max_fuel_kton * 1e6
            min_fuel_bound_kg = GUI_BOUNDS[0][0] if GUI_BOUNDS else 1e5
            if self.selected_max_fuel_kg < min_fuel_bound_kg: raise ValueError(f"Max Fuel must be >= {min_fuel_bound_kg/1e6:.0f} kTon.")

            print("\n--- Configuration Read ---")
            print(f"  Mission Mode: {self.selected_mission_mode}")
            print(f"  Use Magsail: {self.selected_use_magsail}")
            print(f"  Return Payload: {self.selected_return_payload}")
            print(f"  Shield Factor: {self.selected_shield_factor:.2f}")
            print(f"  Max Fuel (kTon): {self.selected_max_fuel_kton:.1f}")

            # === Build the immutable MissionConfig (no global mutation) ===
            # Keep the module-level SHIELD_SAFETY_FACTOR in sync for any legacy
            # code paths that still read it.
            if CORE_LOGIC_IMPORTED and hasattr(legacy, 'SHIELD_SAFETY_FACTOR'):
                legacy.SHIELD_SAFETY_FACTOR = self.selected_shield_factor

        except (tk.TclError, ValueError) as e:
            # --- Stop Progress Bar on Input Error ---
            if self.progress_bar:
                self.progress_bar.stop()
                self.progress_bar.pack_forget() # Hide it again
            self.set_status(f"Error: Invalid Input ({e})")
            messagebox.showerror("Invalid Input", f"Please enter valid settings.\nError: {e}")
            self.run_button.config(state=tk.NORMAL)
            self.simulation_running = False # Reset flag on error
            return
        except Exception as e_config: # Catch other unexpected config errors
             if self.progress_bar: self.progress_bar.stop(); self.progress_bar.pack_forget()
             self.set_status(f"Error: Config Error ({e_config})")
             messagebox.showerror("Config Error", f"An unexpected error occurred during configuration:\n{e_config}")
             self.run_button.config(state=tk.NORMAL)
             self.simulation_running = False
             return

        # --- Build the immutable MissionConfig ONCE, pass it to the thread ---
        max_fuel_kg_for_run = self.selected_max_fuel_kg

        # min brake deceleration follows the same rule as the CLI
        if self.selected_use_magsail:
            min_brake_decel = 0.001 * 9.81
        else:
            min_brake_decel = ACCEL

        self.cfg = MissionConfig(
            use_magsail=self.selected_use_magsail,
            mission_mode=self.selected_mission_mode,
            shield_factor=self.selected_shield_factor,
            max_fuel=max_fuel_kg_for_run,
            return_payload=self.selected_return_payload,
            min_brake_decel=min_brake_decel,
        )
        print(f"Using bounds for this run: {self.cfg.bounds}")

        # --- Start Background Thread ---
        self.set_status("Optimizing...")
        self.results_text.config(state=tk.NORMAL)
        self.results_text.insert(tk.END, f"Using Shield Factor: {self.selected_shield_factor:.2f}\n")
        self.results_text.insert(tk.END, f"Using Max Fuel: {max_fuel_kg_for_run/1e6:.1f} kTon\n")
        self.results_text.insert(tk.END, f"Return payload: {self.selected_return_payload}\n")
        self.results_text.insert(tk.END, "Running optimization (this may take time)...\n")
        self.results_text.see(tk.END)
        self.results_text.config(state=tk.DISABLED)

        sim_thread = threading.Thread(target=self.run_simulation_core,
                                      args=(self.cfg,),
                                      daemon=True)
        sim_thread.start()

    def run_simulation_core(self, cfg: MissionConfig):
        """
        Runs the core optimization and data generation logic.
        This method executes in a separate thread.
        Uses self.after to schedule GUI updates upon completion.

        All per-run tunables travel through *cfg* — we never mutate the
        imported ``legacy`` module's globals from the thread.
        """
        success = False
        error_message = ""
        tb_str = ""
        start_time_optim = time.time()

        # --- Local references to state set before thread start ---
        local_mission_mode = cfg.mission_mode
        local_use_magsail = cfg.use_magsail

        # --- Prepara el diccionario de constantes para helpers y reporte ---
        self.constants_for_plot = {
             'ACCEL': ACCEL, 'V_E': V_E, 'M_BASE': M_BASE, 'M_PAYLOAD': M_PAYLOAD, 'M_STRUCTURE': M_STRUCTURE,
             'RHO_IMPACTORS': RHO_IMPACTORS, 'A_SHIELD': A_SHIELD, 'D_TRAPPIST': D_TRAPPIST,
             'ETA_ABLATIVE': ETA_ABLATIVE, 'MIN_M_SHIELD_REMAINING': MIN_M_SHIELD_REMAINING,
             'SECS_PER_YEAR': SECS_PER_YEAR, 'C_LIGHT': C_LIGHT, 'V_F_BRAKING': V_F_BRAKING,
             'MIN_BRAKE_DECEL_EFFECTIVE': cfg.min_brake_decel,
             'RHO_ISM': RHO_ISM, 'B_COIL_MAX': B_COIL_MAX, 'LINEAR_DENSITY': LINEAR_DENSITY,
             'MU_0': MU_0, 'C_D_MAG': C_D_MAG,
             'SHIELD_SAFETY_FACTOR': cfg.shield_factor,
             'MAX_M_FUEL': cfg.max_fuel,
             'MAX_M_SHIELD': MAX_M_SHIELD, 'MAX_FUEL_BRAKE_FRACTION': MAX_FUEL_BRAKE_FRACTION
        }
        self.sim_results_summary_data = None

        try:
            print(f"\n--- Thread: Running Optimization ---")
            print(f"  Mission Mode: {local_mission_mode}")
            print(f"  Use Magsail: {local_use_magsail}")
            print(f"  Return Payload: {cfg.return_payload}")
            print(f"  Min Brake Decel: {cfg.min_brake_decel:.4f} m/s^2")
            print(f"  Using Shield Factor: {cfg.shield_factor:.2f}")
            print(f"  Using Max Fuel: {cfg.max_fuel/1e6:.1f} kTon")

            # --- Prepara bounds para el optimizador ---
            bounds_optim = cfg.with_bounds_for(local_use_magsail)
            print(f"  Optimizer Bounds Used: {bounds_optim}")

            # --- Ejecuta Optimización ---
            print(f"  Starting differential_evolution (popsize={POPSIZE}, maxiter={MAXITER})...")
            with warnings.catch_warnings():
                 warnings.filterwarnings("ignore", category=RuntimeWarning)
                 warnings.filterwarnings("ignore", category=UserWarning)
                 result_optim = differential_evolution(
                     func=calculate_total_time,
                     bounds=bounds_optim,
                     args=(cfg,),
                     strategy=STRATEGY,
                     maxiter=MAXITER,
                     popsize=POPSIZE,
                     tol=TOL_DE,
                     mutation=MUTATION,
                     recombination=RECOMBINATION,
                     disp=False,
                     updating="deferred",
                     workers=WORKERS,
                 )
            end_time_optim = time.time()
            print(f"--- Thread: Optimization finished in {end_time_optim - start_time_optim:.2f} seconds ---")

            # --- Procesa Resultados de Optimización ---
            if (result_optim.success and np.isfinite(result_optim.fun) and result_optim.fun < np.inf / 1.1):
                optimal_params_raw = result_optim.x
                min_time_objective_val = result_optim.fun

                if local_use_magsail:
                    optimal_m_fuel_total = np.clip(optimal_params_raw[0], bounds_optim[0][0], bounds_optim[0][1])
                    optimal_m_magsail = np.clip(optimal_params_raw[1], bounds_optim[1][0], bounds_optim[1][1])
                    optimal_fuel_brake_fraction = np.clip(optimal_params_raw[2], bounds_optim[2][0], bounds_optim[2][1])
                else:
                    optimal_m_fuel_total = np.clip(optimal_params_raw[0], bounds_optim[0][0], bounds_optim[0][1])
                    optimal_m_magsail = 0.0
                    optimal_fuel_brake_fraction = np.clip(optimal_params_raw[1], bounds_optim[1][0], bounds_optim[1][1])

                self.optimal_params = {
                     'fuel_total': optimal_m_fuel_total,
                     'magsail_mass': optimal_m_magsail,
                     'brake_fraction': optimal_fuel_brake_fraction
                }
                print("--- Thread: Optimization Successful ---")
                print(f"  Optimal Fuel: {optimal_m_fuel_total:.3e} kg")
                print(f"  Optimal Magsail: {optimal_m_magsail:.3e} kg")
                print(f"  Optimal Brake Frac: {optimal_fuel_brake_fraction:.4f}")
                print(f"  Objective Time (s): {min_time_objective_val:.4e}")

                # --- Recalcula Trayectoria Detallada ---
                # _calculate_detailed_trajectory usará el SF de self.constants_for_plot
                print("--- Thread: Recalculating Detailed Trajectory ---")
                detailed_sim_results = self._calculate_detailed_trajectory(self.optimal_params, self.constants_for_plot, cfg=cfg)

                if not detailed_sim_results or not detailed_sim_results.get('outbound_success', False):
                    detail_fail_msg = "Failed detailed trajectory."
                    warnings_list = detailed_sim_results.get('warnings', []) if detailed_sim_results else []
                    # Intenta añadir advertencias específicas si existen
                    if detailed_sim_results and isinstance(detailed_sim_results.get('outbound', {}).get('warnings'), str) and detailed_sim_results['outbound']['warnings']: warnings_list.append("OUT: "+detailed_sim_results['outbound']['warnings'])
                    if detailed_sim_results and isinstance(detailed_sim_results.get('return', {}).get('warnings'), str) and detailed_sim_results['return']['warnings']: warnings_list.append("RET: "+detailed_sim_results['return']['warnings'])
                    if warnings_list: detail_fail_msg += f" Warnings: {' | '.join(warnings_list)}"
                    raise Exception(detail_fail_msg)

                # Guarda resultados detallados para animación/resumen
                self.sim_results_summary_data = detailed_sim_results

                # --- Genera Datos para Gráficos ---
                print("--- Thread: Generating Plot Data ---")
                self.plot_data = generate_plot_data(self.optimal_params,
                                                  detailed_sim_results,
                                                  self.constants_for_plot,
                                                  local_use_magsail,
                                                  local_mission_mode,
                                                  cfg=cfg)

                if self.plot_data is None:
                    raise Exception("Failed to generate plot data (generate_plot_data returned None).")
                print("Finished generating plot data.") # Confirma generación

                # --- Genera Texto Resumen ---
                print("--- Thread: Generating Summary Text ---")
                self.sim_results_summary = self._generate_summary_text(detailed_sim_results, self.optimal_params)
                success = True
                print("--- Thread: Simulation Core Successful ---")

            else: # Optimización falló
                 error_message = f"Optimization Failed. Status: {result_optim.message}"
                 self.sim_results_summary = error_message # Guarda error para mostrar
                 print(f"  {error_message}")
                 success = False

            # --- Programa actualización GUI desde Hilo Principal (Caso Éxito) ---
            # Pasa success y el mensaje de error (que estará vacío en caso de éxito)
            self.after(0, self.simulation_core_finished, success, error_message)

        except Exception as e:
            # Captura errores durante la optimización o los pasos posteriores en el hilo
            error_message = f"Error during simulation core: {type(e).__name__} - {e}"
            print(f"!!! ERROR in run_simulation_core thread !!!")
            print(f"  Error: {error_message}")
            tb_str = traceback.format_exc() # Captura traceback completo
            print(tb_str)
            # Guarda el error y traceback para mostrar en la GUI
            self.sim_results_summary = f"ERROR:\n{error_message}\n\nTRACEBACK:\n{tb_str}"
            success = False

            # --- Programa actualización GUI desde Hilo Principal (Caso Fallo) ---
            # Pasa success=False y el mensaje de error
            self.after(0, self.simulation_core_finished, success, error_message)

        # No hay más código aquí; la función termina y el hilo también.
        # La comunicación con la GUI se hace a través de la llamada programada con self.after()

    def _calculate_detailed_trajectory(self, optimal_params, constants, cfg: MissionConfig = None):
        """
        Recalculates the full trajectory with optimal parameters for outbound and return legs.
        Mimics the logic from the original script's report section.
        Returns a dictionary with detailed phase info.
        Handles the "no drag" case by calculating the required coasting phase.
        (Includes fix for success flag, RETURN LEG IMPLEMENTATION, fix for initial shield estimate, and fix for NameError)
        """
        print("     Entering _calculate_detailed_trajectory...")
        results = {
            'outbound': {}, 'return': {},
            'outbound_success': False, 'return_success': False,
            'warnings': []
        }
        # --- Usa la variable local para evitar NameError ---
        if cfg is None:
            cfg = getattr(self, 'cfg', None)
        local_mission_mode = cfg.mission_mode if cfg else self.selected_mission_mode
        local_use_magsail = cfg.use_magsail if cfg else self.selected_use_magsail
        local_return_payload = cfg.return_payload if cfg else True

        # --- Extract optimal parameters used for BOTH legs ---
        m_fuel_total = optimal_params['fuel_total'] # Fuel per leg
        m_magsail_report = optimal_params['magsail_mass']
        fuel_brake_fraction = optimal_params['brake_fraction'] # Same fraction for both legs
        m_fuel_brake = m_fuel_total * fuel_brake_fraction
        m_fuel_accel = m_fuel_total - m_fuel_brake
        m_sail_mass = 0.0 # Assuming no dedicated sail mass variable

        # --- Extract constants ---
        ACCEL = constants['ACCEL']
        V_E = constants['V_E']
        M_BASE = constants['M_BASE'] # Includes M_PAYLOAD + M_STRUCTURE
        M_PAYLOAD = constants['M_PAYLOAD']
        M_STRUCTURE = constants['M_STRUCTURE']
        RHO_IMPACTORS = constants['RHO_IMPACTORS']
        A_SHIELD = constants['A_SHIELD']
        ETA_ABLATIVE = constants['ETA_ABLATIVE']
        SHIELD_SAFETY_FACTOR = constants['SHIELD_SAFETY_FACTOR']
        MAX_M_SHIELD = constants['MAX_M_SHIELD']
        MIN_M_SHIELD_REMAINING = constants['MIN_M_SHIELD_REMAINING']
        MIN_BRAKE_DECEL_EFFECTIVE = constants['MIN_BRAKE_DECEL_EFFECTIVE']
        RHO_ISM = constants['RHO_ISM']
        B_COIL_MAX = constants['B_COIL_MAX']
        LINEAR_DENSITY = constants['LINEAR_DENSITY']
        MU_0 = constants['MU_0']
        C_D_MAG = constants['C_D_MAG']
        V_F_BRAKING = constants['V_F_BRAKING']
        D_TRAPPIST = constants['D_TRAPPIST']
        SECS_PER_YEAR = constants['SECS_PER_YEAR']
        C_LIGHT = constants['C_LIGHT']

        # ============================================
        # -------- OUTBOUND LEG CALCULATION --------
        # ============================================
        final_cached_data_outbound_dict = None
        try:
            print("         Calculating Outbound Leg Details...")
            # --- Step 0 report: Calculate effective base mass for report ---
            extra_mass_return_fuel_report = 0.0
            # --- CORREGIDO AQUÍ: Usa local_mission_mode ---
            if local_mission_mode == "2":
                extra_mass_return_fuel_report = m_fuel_total
            effective_m_base_outbound = M_BASE + extra_mass_return_fuel_report # Base + Return Fuel
            print(f"              Effective Outbound Base Mass: {effective_m_base_outbound:.3e} kg")

            # --- Step 1: Estimate Initial Shield Mass ---
            # 1a. Estimate Outbound Energy
            E_total_received_est_outbound = 0.0
            v_max_est_shield_out = solve_v_max(m_fuel_accel, m_sail_mass, m_magsail_report, effective_m_base_outbound, 0.0, V_E)
            if np.isnan(v_max_est_shield_out) or v_max_est_shield_out <= V_F_BRAKING: raise ValueError("Invalid Vmax for outbound shield est.")
            avg_v_out = v_max_est_shield_out / 2.0
            time_est_out = D_TRAPPIST / avg_v_out if avg_v_out > 1 else np.inf
            if np.isfinite(time_est_out) and ETA_ABLATIVE > 1e-9 and avg_v_out > 1.0:
                 power_est_out = 0.5 * RHO_IMPACTORS * A_SHIELD * avg_v_out**3
                 E_total_received_est_outbound = power_est_out * time_est_out
            E_total_received_est_outbound = max(0.0, E_total_received_est_outbound)

            # 1b. Estimate Return Energy (only if Mode 2)
            E_total_received_est_return = 0.0
            if local_mission_mode == '2':
                # Use the same base mass that the return leg will actually fly.
                base_mass_for_return_energy_est = M_BASE if local_return_payload else M_STRUCTURE
                v_max_est_shield_ret = solve_v_max(m_fuel_accel, m_sail_mass, m_magsail_report, base_mass_for_return_energy_est, 0.0, V_E)
                if not (np.isnan(v_max_est_shield_ret) or v_max_est_shield_ret <= V_F_BRAKING):
                     avg_v_ret = v_max_est_shield_ret / 2.0
                     time_est_ret = D_TRAPPIST / avg_v_ret if avg_v_ret > 1 else np.inf
                     if np.isfinite(time_est_ret) and ETA_ABLATIVE > 1e-9 and avg_v_ret > 1.0:
                          power_est_ret = 0.5 * RHO_IMPACTORS * A_SHIELD * avg_v_ret**3
                          E_total_received_est_return = power_est_ret * time_est_ret
                E_total_received_est_return = max(0.0, E_total_received_est_return)

            # 1c. Calculate Total Required Shield Mass
            report_E_total_rec_est = E_total_received_est_outbound + E_total_received_est_return
            print(f"              Total Estimated Energy (Outbound{'+Return Approx' if local_mission_mode == '2' else ''}): {report_E_total_rec_est:.3e} J") # Usa local_mission_mode
            if ETA_ABLATIVE <= 1e-9: raise ValueError("ETA_ABLATIVE must be positive.")
            m_shield_req_ideal_rep = report_E_total_rec_est / ETA_ABLATIVE
            report_m_shield_initial = m_shield_req_ideal_rep * SHIELD_SAFETY_FACTOR
            report_m_shield_initial = min(report_m_shield_initial, MAX_M_SHIELD)
            report_m_shield_initial = max(MIN_M_SHIELD_REMAINING + 1.0, report_m_shield_initial)
            results['outbound']['m_shield_initial'] = report_m_shield_initial
            results['outbound']['E_total_rec_est'] = report_E_total_rec_est
            print(f"              Calculated Initial Shield Mass: {report_m_shield_initial:.3e} kg")

            # --- Step 2: Recalculate Vmax with calculated shield ---
            report_v_max = solve_v_max(m_fuel_accel, m_sail_mass, m_magsail_report, effective_m_base_outbound, report_m_shield_initial, V_E)
            if np.isnan(report_v_max) or report_v_max <= V_F_BRAKING: raise ValueError(f"Invalid final Vmax recalc ({report_v_max:.3e})")
            results['outbound']['v_max'] = report_v_max
            print(f"              Recalculated Vmax: {report_v_max:.4e} m/s")

            # --- Step 3: Acceleration Phase (Outbound) ---
            # (Sin cambios aquí)
            if ACCEL <= 1e-9: raise ValueError("Zero ACCEL")
            report_t_accel = report_v_max / ACCEL
            report_d_accel = 0.5 * ACCEL * report_t_accel**2
            try:
                 report_loss_accel = ( (0.125 * RHO_IMPACTORS * A_SHIELD / (ETA_ABLATIVE * ACCEL)) * report_v_max**4
                                       if ETA_ABLATIVE > 1e-9 and ACCEL > 1e-9 and report_v_max > 1.0 else 0.0 )
                 report_loss_accel = max(0.0, min(report_loss_accel, report_m_shield_initial - MIN_M_SHIELD_REMAINING))
            except Exception: report_loss_accel = 0.0
            results['outbound']['t_accel'] = report_t_accel
            results['outbound']['d_accel'] = report_d_accel
            results['outbound']['loss_accel'] = report_loss_accel

            m_shield_at_coast_start_out = max(MIN_M_SHIELD_REMAINING, report_m_shield_initial - report_loss_accel)
            m_total_at_coast_start_out = (effective_m_base_outbound + m_shield_at_coast_start_out + m_sail_mass + m_magsail_report + m_fuel_brake)
            results['outbound']['m_shield_at_coast_start'] = m_shield_at_coast_start_out
            results['outbound']['m_total_at_coast_start'] = m_total_at_coast_start_out
            print(f"              End Accel State: Shield={m_shield_at_coast_start_out:.3e}, TotalMass={m_total_at_coast_start_out:.3e}")

            # --- Step 4: Determine Coast/Brake Split (Outbound) ---
            # (Sin cambios aquí, ya usa variables locales correctas internamente)
            print(f"         Finding coast/brake split (Vmax={report_v_max:.3e})...")
            report_a_eff_at_vmax = calculate_magsail_area(m_magsail_report, report_v_max, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0) if local_use_magsail else 0.0
            report_K_coast = (0.5 * C_D_MAG * report_a_eff_at_vmax * RHO_ISM if np.isfinite(report_a_eff_at_vmax) and report_a_eff_at_vmax > 0 else 0.0)
            report_K_coast = report_K_coast if np.isfinite(report_K_coast) else 0.0
            results['outbound']['K_drag_coast'] = report_K_coast

            v_start_final_brake_report = np.nan
            root_finding_success_outbound = False
            root_finding_cache_outbound = {}
            warning_message_outbound = ""

            # --- No-Drag vs Drag Cases (Outbound) ---
            if report_K_coast <= 1e-30: # No drag case
                 print("              No coasting drag detected. Calculating required coast phase...")
                 root_finding_success_outbound = True
                 warning_message_outbound = "(No coast drag - calculated coast)"
                 v_start_final_brake_report = report_v_max

                 brake_res_direct = calculate_final_braking_phase(
                     report_v_max, m_total_at_coast_start_out, m_shield_at_coast_start_out, m_fuel_brake,
                     effective_m_base_outbound, m_sail_mass, m_magsail_report, 0.0,
                     ACCEL, V_E, V_F_BRAKING, RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE, MIN_BRAKE_DECEL_EFFECTIVE
                 )
                 if not brake_res_direct or not brake_res_direct.get("success"):
                     raise ValueError(f"Failed to calculate direct braking distance in no-drag case: {brake_res_direct.get('message', 'N/A')}")
                 report_d_final_brake_direct = brake_res_direct["distance"]

                 report_d_coast_needed = D_TRAPPIST - report_d_accel - report_d_final_brake_direct
                 if report_d_coast_needed < -1e-3 * D_TRAPPIST:
                     raise ValueError(f"Accel ({report_d_accel:.3e}) + Direct Brake ({report_d_final_brake_direct:.3e}) exceeds D_TRAPPIST in no-drag case.")
                 report_d_coast_needed = max(0.0, report_d_coast_needed)

                 report_t_coast = report_d_coast_needed / report_v_max if report_v_max > 1.0 else 0.0
                 report_loss_coast = 0.0
                 if ETA_ABLATIVE > 1e-9 and report_t_coast > 0 and report_v_max > 1.0:
                      power_coast = 0.5 * RHO_IMPACTORS * A_SHIELD * report_v_max**3
                      report_loss_coast = (power_coast / ETA_ABLATIVE) * report_t_coast
                 report_loss_coast = max(0.0, min(report_loss_coast, m_shield_at_coast_start_out - MIN_M_SHIELD_REMAINING))
                 print(f"              Calculated Coast: d={report_d_coast_needed:.3e} m, t={report_t_coast/SECS_PER_YEAR:.3f} yr, loss={report_loss_coast:.3e} kg")

                 report_m_shield_at_brake_start = max(MIN_M_SHIELD_REMAINING, m_shield_at_coast_start_out - report_loss_coast)
                 report_m_total_at_brake_start = m_total_at_coast_start_out - report_loss_coast
                 print(f"              State before final brake: Shield={report_m_shield_at_brake_start:.3e}, TotalMass={report_m_total_at_brake_start:.3e}")

                 print(f"              Recalculating final braking details from v={report_v_max:.3e} with updated mass and K_drag=0.0")
                 brake_result_final_outbound = calculate_final_braking_phase(
                     report_v_max, report_m_total_at_brake_start, report_m_shield_at_brake_start,
                     m_fuel_brake, effective_m_base_outbound, m_sail_mass, m_magsail_report, 0.0,
                     ACCEL, V_E, V_F_BRAKING, RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE, MIN_BRAKE_DECEL_EFFECTIVE
                 )
                 if not brake_result_final_outbound or not brake_result_final_outbound.get("success"):
                     raise ValueError(f"Failed to recalculate final braking phase in no-drag case: {brake_result_final_outbound.get('message', 'N/A')}")

                 final_cached_data_outbound_dict = {
                     "t_coast": report_t_coast, "d_coast": report_d_coast_needed, "loss_coast": report_loss_coast,
                     "v_start_brake": report_v_max, "m_shield_brake_start": report_m_shield_at_brake_start,
                     "m_total_brake_start": report_m_total_at_brake_start, "K_drag_brake": 0.0,
                     "brake_res": brake_result_final_outbound
                 }
            else: # Drag case
                 local_v_max = report_v_max
                 local_d_accel = report_d_accel
                 local_K_coast = report_K_coast
                 local_m_total_coast_start = m_total_at_coast_start_out
                 local_m_shield_coast_start = m_shield_at_coast_start_out
                 local_fuel_brake = m_fuel_brake
                 local_base = effective_m_base_outbound
                 local_sail = m_sail_mass
                 local_magsail = m_magsail_report
                 local_min_brake_req = MIN_BRAKE_DECEL_EFFECTIVE

                 def objective_find_v_outbound(v_start_guess):
                     nonlocal root_finding_cache_outbound
                     if not (V_F_BRAKING < v_start_guess < local_v_max + 1.0): return np.inf
                     if v_start_guess in root_finding_cache_outbound and root_finding_cache_outbound[v_start_guess].get('diff') is not None:
                         return root_finding_cache_outbound[v_start_guess]['diff']

                     d_coast_needed = 0.0; loss_coast_est = 0.0; t_coast_needed = 0.0
                     m_shield_brake_start_local = local_m_shield_coast_start
                     m_total_brake_start_local = local_m_total_coast_start

                     if v_start_guess < local_v_max - 1e-3:
                         try:
                             if v_start_guess <= 1e-6: return np.inf
                             v_start_c, v_end_c = local_v_max, v_start_guess
                             ratio = v_start_c / v_end_c
                             if ratio <= 1.0: return np.inf
                             t_coast_est = (local_m_total_coast_start / local_K_coast) * (1.0 / v_end_c - 1.0 / v_start_c) if local_K_coast > 1e-30 else np.inf
                             t_coast_est = max(0.0, t_coast_est) if np.isfinite(t_coast_est) else 0.0
                             v_avg_coast = (v_start_c + v_end_c) / 2.0
                             power_avg_coast = 0.5 * RHO_IMPACTORS * A_SHIELD * v_avg_coast**3 if RHO_IMPACTORS > 0 and A_SHIELD > 0 and v_avg_coast > 1.0 else 0.0
                             loss_coast_est = (power_avg_coast / ETA_ABLATIVE) * t_coast_est if ETA_ABLATIVE > 1e-9 and t_coast_est > 0 else 0.0
                             loss_coast_est = max(0.0, min(loss_coast_est, local_m_shield_coast_start - MIN_M_SHIELD_REMAINING))
                             m_avg_coast = local_m_total_coast_start - loss_coast_est / 2.0
                             if m_avg_coast <= 0 : return np.inf
                             if local_K_coast <= 1e-30:
                                 t_coast_needed = np.inf; d_coast_needed = np.inf
                             else:
                                 t_coast_needed = (m_avg_coast / local_K_coast) * (1.0 / v_end_c - 1.0 / v_start_c)
                                 d_coast_needed = (m_avg_coast / local_K_coast) * np.log(ratio)
                             if not (np.isfinite(d_coast_needed) and np.isfinite(t_coast_needed)) or d_coast_needed < 0 or t_coast_needed < 0: return np.inf
                             m_shield_brake_start_local = max(MIN_M_SHIELD_REMAINING, local_m_shield_coast_start - loss_coast_est)
                             m_total_brake_start_local = local_m_total_coast_start - loss_coast_est
                         except (ValueError, OverflowError, RuntimeWarning, ZeroDivisionError): return np.inf

                     a_eff_brake = calculate_magsail_area(local_magsail, v_start_guess, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0) if local_use_magsail else 0.0
                     K_drag_brake = (0.5 * C_D_MAG * a_eff_brake * RHO_ISM if np.isfinite(a_eff_brake) and a_eff_brake > 0 else 0.0)
                     if not np.isfinite(K_drag_brake): K_drag_brake = 0.0

                     try:
                         brake_res = calculate_final_braking_phase(
                             v_start_guess, m_total_brake_start_local, m_shield_brake_start_local, local_fuel_brake,
                             local_base, local_sail, local_magsail, K_drag_brake,
                             ACCEL, V_E, V_F_BRAKING, RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE, local_min_brake_req
                         )
                     except Exception as e_brake_obj:
                         print(f"WARN_OBJ_BRAKE: Error in calculate_final_braking_phase for v_guess={v_start_guess:.3e}: {e_brake_obj}")
                         brake_res = None

                     cache_entry = { "t_coast": t_coast_needed, "d_coast": d_coast_needed, "loss_coast": loss_coast_est,
                                     "v_start_brake": v_start_guess, "brake_res": brake_res,
                                     "m_shield_brake_start": m_shield_brake_start_local,
                                     "m_total_brake_start": m_total_brake_start_local,
                                     "K_drag_brake": K_drag_brake, "diff": np.inf }
                     root_finding_cache_outbound[v_start_guess] = cache_entry
                     if not brake_res or not brake_res.get("success", False): return np.inf
                     d_brake = brake_res["distance"]
                     d_total = local_d_accel + d_coast_needed + d_brake
                     diff = d_total - D_TRAPPIST
                     root_finding_cache_outbound[v_start_guess]['diff'] = diff
                     return diff

                 # --- Execute Root Finding (brentq + fallback) ---
                 v_low_bound, v_high_bound = V_F_BRAKING + 1.0, report_v_max
                 if v_low_bound >= v_high_bound - 1e-3:
                     f_high_only = objective_find_v_outbound(v_high_bound)
                     if np.isinf(f_high_only): warning_message_outbound += "WARN_OUT: Edge v_high eval failed. "
                     elif abs(f_high_only) < max(D_TRAPPIST * 1e-5, 1e-3): v_start_final_brake_report = v_high_bound; root_finding_success_outbound = True
                     else: warning_message_outbound += f"WARN_OUT: Edge failed (diff={f_high_only:.3e}). "
                 else:
                     f_low = objective_find_v_outbound(v_low_bound)
                     f_high = objective_find_v_outbound(v_high_bound)
                     if np.isinf(f_low) or np.isinf(f_high):
                         if v_low_bound in root_finding_cache_outbound or v_high_bound in root_finding_cache_outbound:
                             warning_message_outbound += "WARN_OUT: Obj invalid at bound, cache exists. "
                         else:
                              valid_cache_keys = [k for k,v in root_finding_cache_outbound.items() if np.isfinite(v.get('diff', np.inf))]
                              if not valid_cache_keys:
                                  raise ValueError("Outbound report root obj invalid at bounds and cache empty/invalid.")
                              else:
                                  warning_message_outbound += "WARN_OUT: Obj invalid at bounds, attempting fallback. "

                     if not root_finding_success_outbound and np.isfinite(f_low) and abs(f_low) < max(D_TRAPPIST * 1e-5, 1e-3): v_start_final_brake_report = v_low_bound; root_finding_success_outbound = True
                     if not root_finding_success_outbound and np.isfinite(f_high) and abs(f_high) < max(D_TRAPPIST * 1e-5, 1e-3): v_start_final_brake_report = v_high_bound; root_finding_success_outbound = True

                     if not root_finding_success_outbound and np.isfinite(f_low) and np.isfinite(f_high) and np.sign(f_low) == np.sign(f_high):
                         warning_message_outbound += f"WARN_OUT: No sign change (f_low={f_low:.2e}, f_high={f_high:.2e}). "
                     elif not root_finding_success_outbound:
                          try:
                              sol_v_start = root_scalar(objective_find_v_outbound, bracket=[v_low_bound, v_high_bound], method="brentq", xtol=1e-3, rtol=1e-6)
                              if sol_v_start.converged:
                                  v_start_final_brake_report = np.clip(sol_v_start.root, v_low_bound, v_high_bound)
                                  root_finding_success_outbound = True
                              else: warning_message_outbound += "WARN_OUT: Brentq fail converge. "
                          except (ValueError, RuntimeError) as e_root: warning_message_outbound += f"WARN_OUT: Brentq err ({type(e_root).__name__}). "

                 # Fallback Minimization if needed
                 if not root_finding_success_outbound:
                     warning_message_outbound += "Trying fallback minimize_scalar. "
                     try:
                         def min_abs_obj_outbound(v): obj_val = objective_find_v_outbound(v); return abs(obj_val) if np.isfinite(obj_val) else np.inf
                         min_res = minimize_scalar(min_abs_obj_outbound, bounds=[v_low_bound, v_high_bound], method="bounded", options={"xatol": 1e-2})
                         if min_res.success and min_res.x is not None:
                             final_obj_val_at_min = objective_find_v_outbound(min_res.x)
                             if abs(final_obj_val_at_min) < max(D_TRAPPIST * 5e-3, 1.0):
                                  v_start_final_brake_report = np.clip(min_res.x, v_low_bound, v_high_bound)
                                  root_finding_success_outbound = True
                                  warning_message_outbound += f"Fallback OK (v={v_start_final_brake_report:.3e}). "
                             else: warning_message_outbound += f"Fallback fail (min_diff={final_obj_val_at_min:.2e}). "
                         else: warning_message_outbound += "Fallback minimize_scalar failed. "
                     except Exception as e_min: warning_message_outbound += f"Fallback err ({type(e_min).__name__}). "

                 # Final check / Cache fallback
                 if not root_finding_success_outbound or np.isnan(v_start_final_brake_report):
                     best_v_cache = min(root_finding_cache_outbound.keys(), key=lambda v: abs(root_finding_cache_outbound[v]['diff']) if np.isfinite(root_finding_cache_outbound[v]['diff']) else np.inf) if root_finding_cache_outbound else None
                     if best_v_cache is not None and np.isfinite(root_finding_cache_outbound[best_v_cache]['diff']):
                          min_diff_cache = root_finding_cache_outbound[best_v_cache]['diff']
                          if abs(min_diff_cache) < D_TRAPPIST * 0.05:
                              print(f"              WARN_OUT: Root finding ultimately failed ({warning_message_outbound}). Using best cached value with diff {min_diff_cache:.2e}.")
                              v_start_final_brake_report = best_v_cache
                              root_finding_success_outbound = True
                              warning_message_outbound += f" Used cached v_start_brake (last resort, diff={min_diff_cache:.2e})."
                          else:
                              raise ValueError(f"Outbound root finding failed, best cached error too high ({min_diff_cache:.2e}). Warnings: {warning_message_outbound}")
                     else:
                          raise ValueError(f"Outbound root finding failed and cache empty/invalid. Warnings: {warning_message_outbound}")

                 print(f"              Determined Outbound v_start_brake: {v_start_final_brake_report:.4e} m/s")
                 if v_start_final_brake_report not in root_finding_cache_outbound:
                     _ = objective_find_v_outbound(v_start_final_brake_report)
                     if v_start_final_brake_report not in root_finding_cache_outbound:
                          raise ValueError("Cache still not populated for final V_start_brake_report (Outbound).")
                 final_cached_data_outbound_dict = root_finding_cache_outbound[v_start_final_brake_report]

            # --- Final check if results dict was created ---
            if final_cached_data_outbound_dict is None:
                raise RuntimeError("Internal error: final_cached_data_outbound_dict not set after conditional paths")

            # --- Step 5: Final Outbound Phase Details ---
            report_t_coast = final_cached_data_outbound_dict["t_coast"]
            report_d_coast = final_cached_data_outbound_dict["d_coast"]
            report_loss_coast = final_cached_data_outbound_dict["loss_coast"]
            report_m_shield_at_brake_start = final_cached_data_outbound_dict["m_shield_brake_start"]
            report_m_total_at_brake_start = final_cached_data_outbound_dict["m_total_brake_start"]
            report_K_drag_mag_final_brake = final_cached_data_outbound_dict.get("K_drag_brake", 0.0)
            brake_result_final_outbound = final_cached_data_outbound_dict["brake_res"]

            if not brake_result_final_outbound or not brake_result_final_outbound.get("success"):
                 raise ValueError(f"Final outbound braking calculation failed: {brake_result_final_outbound.get('message', 'N/A') if brake_result_final_outbound else 'Result is None'}")

            report_t_final_brake = brake_result_final_outbound["time"]
            report_d_final_brake = brake_result_final_outbound["distance"]
            report_fuel_used_brake = brake_result_final_outbound["fuel_used"]
            report_loss_brake = brake_result_final_outbound["shield_lost"]
            report_m_total_end_journey_outbound = brake_result_final_outbound["final_mass"]
            report_m_shield_end_journey_outbound_ode = brake_result_final_outbound["final_shield"]

            total_shield_lost_outbound = report_loss_accel + report_loss_coast + report_loss_brake
            correct_m_shield_end_journey_outbound = max(MIN_M_SHIELD_REMAINING, report_m_shield_initial - total_shield_lost_outbound)
            report_m_shield_end_journey_outbound = correct_m_shield_end_journey_outbound

            results['outbound']['v_start_brake'] = v_start_final_brake_report
            results['outbound']['t_coast'] = report_t_coast
            results['outbound']['d_coast'] = report_d_coast
            results['outbound']['loss_coast'] = report_loss_coast
            results['outbound']['m_shield_at_brake_start'] = report_m_shield_at_brake_start
            results['outbound']['m_total_at_brake_start'] = report_m_total_at_brake_start
            results['outbound']['K_drag_mag_final_brake'] = report_K_drag_mag_final_brake
            results['outbound']['t_brake'] = report_t_final_brake
            results['outbound']['d_brake'] = report_d_final_brake
            results['outbound']['fuel_used_brake'] = report_fuel_used_brake
            results['outbound']['loss_brake'] = report_loss_brake
            results['outbound']['m_total_end'] = report_m_total_end_journey_outbound
            results['outbound']['m_shield_end'] = report_m_shield_end_journey_outbound
            results['outbound']['total_shield_lost'] = total_shield_lost_outbound
            results['outbound']['warnings'] = warning_message_outbound

            results['outbound']['m_fuel_total'] = m_fuel_total
            results['outbound']['m_magsail_mass'] = m_magsail_report

            total_dist_out = report_d_accel + report_d_coast + report_d_final_brake
            dist_err_out = abs(total_dist_out - D_TRAPPIST) / D_TRAPPIST if D_TRAPPIST > 0 else abs(total_dist_out)
            print(f"         Final Outbound Dist Check: {total_dist_out:.4e} m (Err: {dist_err_out:.2e})")
            if dist_err_out > 0.05:
                results['warnings'].append(f"WARN_OUT: Significant distance mismatch ({dist_err_out*100:.2f}%)")

            # --- Set Outbound Success Flag ---
            results['outbound_success'] = True
            print("         Outbound Leg Calculation Successful.")

        except Exception as e_outbound:
             print(f"!!! Error during OUTBOUND detailed trajectory calculation: {e_outbound}")
             # traceback.print_exc()
             results['warnings'].append(f"ERROR_OUTBOUND_DETAIL: {type(e_outbound).__name__} - {e_outbound}")
             results['outbound_success'] = False

        # ===========================================
        # -------- RETURN LEG CALCULATION ---------
        # ===========================================
        final_cached_data_return_dict = None
        if local_mission_mode == '2' and results['outbound_success']:
            try:
                print("         Calculating Return Leg Details...")

                # --- Initial State for Return Leg ---
                m_shield_initial_return = results['outbound']['m_shield_end']
                m_total_start_return_with_payload = results['outbound']['m_total_end']
                m_fuel_total_return = m_fuel_total
                fuel_brake_fraction_return = fuel_brake_fraction
                m_fuel_brake_return = m_fuel_total_return * fuel_brake_fraction_return
                m_fuel_accel_return = m_fuel_total_return - m_fuel_brake_return
                m_magsail_return = m_magsail_report
                m_sail_mass_return = m_sail_mass

                if m_shield_initial_return <= MIN_M_SHIELD_REMAINING * 1.01:
                    raise ValueError(f"Insufficient shield mass ({m_shield_initial_return:.3e} kg) remaining for return journey.")

                # Respect the user's choice: full base (payload+structure)
                # if payload returns, otherwise only the structure.
                effective_m_base_return = M_BASE if local_return_payload else M_STRUCTURE
                m_total_start_return_no_payload = m_total_start_return_with_payload - (M_PAYLOAD if local_return_payload else 0.0)
                if m_total_start_return_no_payload <= 0:
                     raise ValueError("Total mass became non-positive after dropping payload.")

                results['return']['m_shield_initial'] = m_shield_initial_return
                print(f"              Initial Return State: Shield={m_shield_initial_return:.3e}, TotalMass(no payload)={m_total_start_return_no_payload:.3e}")
                print(f"              Return Fuel: Accel={m_fuel_accel_return:.3e}, Brake={m_fuel_brake_return:.3e}")
                print(f"              Effective Return Base Mass (Structure): {effective_m_base_return:.3e} kg")

                # --- Recalculate Vmax for Return ---
                return_v_max = solve_v_max(m_fuel_accel_return, m_sail_mass_return, m_magsail_return,
                                           effective_m_base_return, m_shield_initial_return, V_E)
                if np.isnan(return_v_max) or return_v_max <= V_F_BRAKING:
                    raise ValueError(f"Invalid Vmax calculated for return leg ({return_v_max:.3e})")
                results['return']['v_max'] = return_v_max
                print(f"              Recalculated Return Vmax: {return_v_max:.4e} m/s")

                # --- Return Acceleration Phase ---
                if ACCEL <= 1e-9: raise ValueError("Zero ACCEL")
                return_t_accel = return_v_max / ACCEL
                return_d_accel = 0.5 * ACCEL * return_t_accel**2
                try:
                    return_loss_accel = ( (0.125 * RHO_IMPACTORS * A_SHIELD / (ETA_ABLATIVE * ACCEL)) * return_v_max**4
                                          if ETA_ABLATIVE > 1e-9 and ACCEL > 1e-9 and return_v_max > 1.0 else 0.0 )
                    return_loss_accel = max(0.0, min(return_loss_accel, m_shield_initial_return - MIN_M_SHIELD_REMAINING))
                except Exception: return_loss_accel = 0.0
                results['return']['t_accel'] = return_t_accel
                results['return']['d_accel'] = return_d_accel
                results['return']['loss_accel'] = return_loss_accel

                m_shield_at_coast_start_return = max(MIN_M_SHIELD_REMAINING, m_shield_initial_return - return_loss_accel)
                m_total_at_coast_start_return = m_total_start_return_no_payload - m_fuel_accel_return - return_loss_accel
                check_mass = effective_m_base_return + m_shield_at_coast_start_return + m_sail_mass_return + m_magsail_return + m_fuel_brake_return
                if abs(m_total_at_coast_start_return - check_mass) / m_total_at_coast_start_return > 1e-6:
                     print(f"WARN_RETURN: Mass mismatch at return coast start: {m_total_at_coast_start_return:.3e} vs {check_mass:.3e}")

                results['return']['m_shield_at_coast_start'] = m_shield_at_coast_start_return
                results['return']['m_total_at_coast_start'] = m_total_at_coast_start_return
                print(f"              End Return Accel State: Shield={m_shield_at_coast_start_return:.3e}, TotalMass={m_total_at_coast_start_return:.3e}")

                # --- Determine Return Coast/Brake Split ---
                print(f"         Finding return coast/brake split (Vmax={return_v_max:.3e})...")
                return_a_eff_at_vmax = calculate_magsail_area(m_magsail_return, return_v_max, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0) if local_use_magsail else 0.0
                return_K_coast = (0.5 * C_D_MAG * return_a_eff_at_vmax * RHO_ISM if np.isfinite(return_a_eff_at_vmax) and return_a_eff_at_vmax > 0 else 0.0)
                return_K_coast = return_K_coast if np.isfinite(return_K_coast) else 0.0
                results['return']['K_drag_coast'] = return_K_coast

                v_start_final_brake_return = np.nan
                root_finding_success_return = False
                root_finding_cache_return = {}
                warning_message_return = ""

                # --- No-Drag vs Drag Cases (Return) ---
                if return_K_coast <= 1e-30: # No drag case
                    print("              No return coasting drag detected. Calculating required coast phase...")
                    root_finding_success_return = True
                    warning_message_return = "(No coast drag ret - calculated coast)"
                    v_start_final_brake_return = return_v_max

                    brake_res_direct_ret = calculate_final_braking_phase(
                        return_v_max, m_total_at_coast_start_return, m_shield_at_coast_start_return, m_fuel_brake_return,
                        effective_m_base_return, m_sail_mass_return, m_magsail_return, 0.0,
                        ACCEL, V_E, V_F_BRAKING, RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE, MIN_BRAKE_DECEL_EFFECTIVE
                    )
                    if not brake_res_direct_ret or not brake_res_direct_ret.get("success"):
                        raise ValueError(f"Failed to calculate direct return braking distance in no-drag case: {brake_res_direct_ret.get('message', 'N/A')}")
                    return_d_final_brake_direct = brake_res_direct_ret["distance"]

                    return_d_coast_needed = D_TRAPPIST - return_d_accel - return_d_final_brake_direct
                    if return_d_coast_needed < -1e-3 * D_TRAPPIST:
                        raise ValueError(f"Return Accel ({return_d_accel:.3e}) + Direct Brake ({return_d_final_brake_direct:.3e}) exceeds D_TRAPPIST.")
                    return_d_coast_needed = max(0.0, return_d_coast_needed)

                    return_t_coast = return_d_coast_needed / return_v_max if return_v_max > 1.0 else 0.0
                    return_loss_coast = 0.0
                    if ETA_ABLATIVE > 1e-9 and return_t_coast > 0 and return_v_max > 1.0:
                        power_coast_ret = 0.5 * RHO_IMPACTORS * A_SHIELD * return_v_max**3
                        return_loss_coast = (power_coast_ret / ETA_ABLATIVE) * return_t_coast
                    return_loss_coast = max(0.0, min(return_loss_coast, m_shield_at_coast_start_return - MIN_M_SHIELD_REMAINING))
                    print(f"              Calculated Return Coast: d={return_d_coast_needed:.3e} m, t={return_t_coast/SECS_PER_YEAR:.3f} yr, loss={return_loss_coast:.3e} kg")

                    m_shield_at_brake_start_return = max(MIN_M_SHIELD_REMAINING, m_shield_at_coast_start_return - return_loss_coast)
                    m_total_at_brake_start_return = m_total_at_coast_start_return - return_loss_coast
                    print(f"              State before final return brake: Shield={m_shield_at_brake_start_return:.3e}, TotalMass={m_total_at_brake_start_return:.3e}")

                    print(f"              Recalculating final return braking details from v={return_v_max:.3e} with updated mass and K_drag=0.0")
                    brake_result_final_return = calculate_final_braking_phase(
                        return_v_max, m_total_at_brake_start_return, m_shield_at_brake_start_return,
                        m_fuel_brake_return, effective_m_base_return, m_sail_mass_return, m_magsail_return, 0.0,
                        ACCEL, V_E, V_F_BRAKING, RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE, MIN_BRAKE_DECEL_EFFECTIVE
                    )
                    if not brake_result_final_return or not brake_result_final_return.get("success"):
                        raise ValueError(f"Failed to recalculate final return braking phase in no-drag case: {brake_result_final_return.get('message', 'N/A')}")

                    final_cached_data_return_dict = {
                        "t_coast": return_t_coast, "d_coast": return_d_coast_needed, "loss_coast": return_loss_coast,
                        "v_start_brake": return_v_max, "m_shield_brake_start": m_shield_at_brake_start_return,
                        "m_total_brake_start": m_total_at_brake_start_return, "K_drag_brake": 0.0,
                        "brake_res": brake_result_final_return
                    }

                else: # Drag case for return leg
                    local_v_max_ret = return_v_max
                    local_d_accel_ret = return_d_accel
                    local_K_coast_ret = return_K_coast
                    local_m_total_coast_start_ret = m_total_at_coast_start_return
                    local_m_shield_coast_start_ret = m_shield_at_coast_start_return
                    local_fuel_brake_ret = m_fuel_brake_return
                    local_base_ret = effective_m_base_return
                    local_sail_ret = m_sail_mass_return
                    local_magsail_ret = m_magsail_return
                    local_min_brake_req_ret = MIN_BRAKE_DECEL_EFFECTIVE

                    def objective_find_v_return(v_start_guess_ret):
                        nonlocal root_finding_cache_return
                        if not (V_F_BRAKING < v_start_guess_ret < local_v_max_ret + 1.0): return np.inf
                        if v_start_guess_ret in root_finding_cache_return and root_finding_cache_return[v_start_guess_ret].get('diff') is not None:
                            return root_finding_cache_return[v_start_guess_ret]['diff']

                        d_coast_needed_ret = 0.0; loss_coast_est_ret = 0.0; t_coast_needed_ret = 0.0
                        m_shield_brake_start_local_ret = local_m_shield_coast_start_ret
                        m_total_brake_start_local_ret = local_m_total_coast_start_ret

                        if v_start_guess_ret < local_v_max_ret - 1e-3:
                            try:
                                if v_start_guess_ret <= 1e-6: return np.inf
                                v_start_c_ret, v_end_c_ret = local_v_max_ret, v_start_guess_ret
                                ratio_ret = v_start_c_ret / v_end_c_ret
                                if ratio_ret <= 1.0: return np.inf
                                t_coast_est_ret = (local_m_total_coast_start_ret / local_K_coast_ret) * (1.0 / v_end_c_ret - 1.0 / v_start_c_ret) if local_K_coast_ret > 1e-30 else np.inf
                                t_coast_est_ret = max(0.0, t_coast_est_ret) if np.isfinite(t_coast_est_ret) else 0.0
                                v_avg_coast_ret = (v_start_c_ret + v_end_c_ret) / 2.0
                                power_avg_coast_ret = 0.5 * RHO_IMPACTORS * A_SHIELD * v_avg_coast_ret**3 if RHO_IMPACTORS > 0 and A_SHIELD > 0 and v_avg_coast_ret > 1.0 else 0.0
                                loss_coast_est_ret = (power_avg_coast_ret / ETA_ABLATIVE) * t_coast_est_ret if ETA_ABLATIVE > 1e-9 and t_coast_est_ret > 0 else 0.0
                                loss_coast_est_ret = max(0.0, min(loss_coast_est_ret, local_m_shield_coast_start_ret - MIN_M_SHIELD_REMAINING))
                                m_avg_coast_ret = local_m_total_coast_start_ret - loss_coast_est_ret / 2.0
                                if m_avg_coast_ret <= 0 : return np.inf
                                if local_K_coast_ret <= 1e-30:
                                    t_coast_needed_ret = np.inf; d_coast_needed_ret = np.inf
                                else:
                                    t_coast_needed_ret = (m_avg_coast_ret / local_K_coast_ret) * (1.0 / v_end_c_ret - 1.0 / v_start_c_ret)
                                    d_coast_needed_ret = (m_avg_coast_ret / local_K_coast_ret) * np.log(ratio_ret)
                                if not (np.isfinite(d_coast_needed_ret) and np.isfinite(t_coast_needed_ret)) or d_coast_needed_ret < 0 or t_coast_needed_ret < 0: return np.inf
                                m_shield_brake_start_local_ret = max(MIN_M_SHIELD_REMAINING, local_m_shield_coast_start_ret - loss_coast_est_ret)
                                m_total_brake_start_local_ret = local_m_total_coast_start_ret - loss_coast_est_ret
                            except (ValueError, OverflowError, RuntimeWarning, ZeroDivisionError): return np.inf

                        a_eff_brake_ret = calculate_magsail_area(local_magsail_ret, v_start_guess_ret, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0) if local_use_magsail else 0.0
                        K_drag_brake_ret = (0.5 * C_D_MAG * a_eff_brake_ret * RHO_ISM if np.isfinite(a_eff_brake_ret) and a_eff_brake_ret > 0 else 0.0)
                        if not np.isfinite(K_drag_brake_ret): K_drag_brake_ret = 0.0

                        try:
                            brake_res_ret = calculate_final_braking_phase(
                                v_start_guess_ret, m_total_brake_start_local_ret, m_shield_brake_start_local_ret, local_fuel_brake_ret,
                                local_base_ret, local_sail_ret, local_magsail_ret, K_drag_brake_ret,
                                ACCEL, V_E, V_F_BRAKING, RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE, local_min_brake_req_ret
                            )
                        except Exception as e_brake_obj_ret:
                            print(f"WARN_OBJ_BRAKE_RET: Error in calculate_final_braking_phase for v_guess={v_start_guess_ret:.3e}: {e_brake_obj_ret}")
                            brake_res_ret = None

                        cache_entry_ret = { "t_coast": t_coast_needed_ret, "d_coast": d_coast_needed_ret, "loss_coast": loss_coast_est_ret,
                                        "v_start_brake": v_start_guess_ret, "brake_res": brake_res_ret,
                                        "m_shield_brake_start": m_shield_brake_start_local_ret,
                                        "m_total_brake_start": m_total_brake_start_local_ret,
                                        "K_drag_brake": K_drag_brake_ret, "diff": np.inf }
                        root_finding_cache_return[v_start_guess_ret] = cache_entry_ret
                        if not brake_res_ret or not brake_res_ret.get("success", False): return np.inf
                        d_brake_ret = brake_res_ret["distance"]
                        d_total_ret = local_d_accel_ret + d_coast_needed_ret + d_brake_ret
                        diff_ret = d_total_ret - D_TRAPPIST
                        root_finding_cache_return[v_start_guess_ret]['diff'] = diff_ret
                        return diff_ret

                    # --- Execute Root Finding (Return, brentq + fallback) ---
                    v_low_bound_ret, v_high_bound_ret = V_F_BRAKING + 1.0, return_v_max
                    if v_low_bound_ret >= v_high_bound_ret - 1e-3:
                        f_high_only_ret = objective_find_v_return(v_high_bound_ret)
                        if np.isinf(f_high_only_ret): warning_message_return += "WARN_RET: Edge v_high eval failed. "
                        elif abs(f_high_only_ret) < max(D_TRAPPIST * 1e-5, 1e-3): v_start_final_brake_return = v_high_bound_ret; root_finding_success_return = True
                        else: warning_message_return += f"WARN_RET: Edge failed (diff={f_high_only_ret:.3e}). "
                    else:
                        f_low_ret = objective_find_v_return(v_low_bound_ret)
                        f_high_ret = objective_find_v_return(v_high_bound_ret)
                        if np.isinf(f_low_ret) or np.isinf(f_high_ret):
                            if v_low_bound_ret in root_finding_cache_return or v_high_bound_ret in root_finding_cache_return:
                                warning_message_return += "WARN_RET: Obj invalid at bound, cache exists. "
                            else:
                                valid_cache_keys_ret = [k for k,v in root_finding_cache_return.items() if np.isfinite(v.get('diff', np.inf))]
                                if not valid_cache_keys_ret: raise ValueError("Return report root obj invalid at bounds and cache empty/invalid.")
                                else: warning_message_return += "WARN_RET: Obj invalid at bounds, attempting fallback. "

                        if not root_finding_success_return and np.isfinite(f_low_ret) and abs(f_low_ret) < max(D_TRAPPIST * 1e-5, 1e-3): v_start_final_brake_return = v_low_bound_ret; root_finding_success_return = True
                        if not root_finding_success_return and np.isfinite(f_high_ret) and abs(f_high_ret) < max(D_TRAPPIST * 1e-5, 1e-3): v_start_final_brake_return = v_high_bound_ret; root_finding_success_return = True

                        if not root_finding_success_return and np.isfinite(f_low_ret) and np.isfinite(f_high_ret) and np.sign(f_low_ret) == np.sign(f_high_ret):
                            warning_message_return += f"WARN_RET: No sign change (f_low={f_low_ret:.2e}, f_high={f_high_ret:.2e}). "
                        elif not root_finding_success_return:
                            try:
                                sol_v_start_ret = root_scalar(objective_find_v_return, bracket=[v_low_bound_ret, v_high_bound_ret], method="brentq", xtol=1e-3, rtol=1e-6)
                                if sol_v_start_ret.converged:
                                    v_start_final_brake_return = np.clip(sol_v_start_ret.root, v_low_bound_ret, v_high_bound_ret)
                                    root_finding_success_return = True
                                else: warning_message_return += "WARN_RET: Brentq fail converge. "
                            except (ValueError, RuntimeError) as e_root_ret: warning_message_return += f"WARN_RET: Brentq err ({type(e_root_ret).__name__}). "

                    # Fallback Minimization if needed (Return)
                    if not root_finding_success_return:
                        warning_message_return += "Trying fallback minimize_scalar (Return). "
                        try:
                            def min_abs_obj_return(v): obj_val_ret = objective_find_v_return(v); return abs(obj_val_ret) if np.isfinite(obj_val_ret) else np.inf
                            min_res_ret = minimize_scalar(min_abs_obj_return, bounds=[v_low_bound_ret, v_high_bound_ret], method="bounded", options={"xatol": 1e-2})
                            if min_res_ret.success and min_res_ret.x is not None:
                                final_obj_val_at_min_ret = objective_find_v_return(min_res_ret.x)
                                if abs(final_obj_val_at_min_ret) < max(D_TRAPPIST * 5e-3, 1.0): # Relaxed tolerance
                                    v_start_final_brake_return = np.clip(min_res_ret.x, v_low_bound_ret, v_high_bound_ret)
                                    root_finding_success_return = True
                                    warning_message_return += f"Fallback OK (v={v_start_final_brake_return:.3e}). "
                                else: warning_message_return += f"Fallback fail (min_diff={final_obj_val_at_min_ret:.2e}). "
                            else: warning_message_return += "Fallback minimize_scalar failed. "
                        except Exception as e_min_ret: warning_message_return += f"Fallback err ({type(e_min_ret).__name__}). "

                    # Final check / Cache fallback (Return)
                    if not root_finding_success_return or np.isnan(v_start_final_brake_return):
                        best_v_cache_ret = min(root_finding_cache_return.keys(), key=lambda v: abs(root_finding_cache_return[v]['diff']) if np.isfinite(root_finding_cache_return[v]['diff']) else np.inf) if root_finding_cache_return else None
                        if best_v_cache_ret is not None and np.isfinite(root_finding_cache_return[best_v_cache_ret]['diff']):
                            min_diff_cache_ret = root_finding_cache_return[best_v_cache_ret]['diff']
                            if abs(min_diff_cache_ret) < D_TRAPPIST * 0.05:
                                print(f"              WARN_RET: Root finding ultimately failed ({warning_message_return}). Using best cached value with diff {min_diff_cache_ret:.2e}.")
                                v_start_final_brake_return = best_v_cache_ret
                                root_finding_success_return = True
                                warning_message_return += f" Used cached v_start_brake (last resort, diff={min_diff_cache_ret:.2e})."
                            else:
                                raise ValueError(f"Return root finding failed, best cached error too high ({min_diff_cache_ret:.2e}). Warnings: {warning_message_return}")
                        else:
                            raise ValueError(f"Return root finding failed and cache empty/invalid. Warnings: {warning_message_return}")

                    # Store final results dict for return leg
                    print(f"              Determined Return v_start_brake: {v_start_final_brake_return:.4e} m/s")
                    if v_start_final_brake_return not in root_finding_cache_return:
                         _ = objective_find_v_return(v_start_final_brake_return)
                         if v_start_final_brake_return not in root_finding_cache_return:
                              raise ValueError("Cache still not populated for final V_start_brake_report (Return).")
                         else:
                             final_cached_data_return_dict = root_finding_cache_return[v_start_final_brake_return]
                    else:
                         final_cached_data_return_dict = root_finding_cache_return[v_start_final_brake_return]


                # --- Final check if return results dict was created ---
                if final_cached_data_return_dict is None:
                     raise RuntimeError("Internal error: final_cached_data_return_dict not set after conditional paths")

                # --- Step 5: Final Return Phase Details ---
                return_t_coast = final_cached_data_return_dict["t_coast"]
                return_d_coast = final_cached_data_return_dict["d_coast"]
                return_loss_coast = final_cached_data_return_dict["loss_coast"]
                return_m_shield_at_brake_start = final_cached_data_return_dict["m_shield_brake_start"]
                return_m_total_at_brake_start = final_cached_data_return_dict["m_total_brake_start"]
                return_K_drag_mag_final_brake = final_cached_data_return_dict.get("K_drag_brake", 0.0)
                brake_result_final_return = final_cached_data_return_dict["brake_res"]

                if not brake_result_final_return or not brake_result_final_return.get("success"):
                    raise ValueError(f"Final return braking calculation failed: {brake_result_final_return.get('message', 'N/A') if brake_result_final_return else 'Result is None'}")

                return_t_final_brake = brake_result_final_return["time"]
                return_d_final_brake = brake_result_final_return["distance"]
                return_fuel_used_brake = brake_result_final_return["fuel_used"]
                return_loss_brake = brake_result_final_return["shield_lost"]
                report_m_total_end_journey_return = brake_result_final_return["final_mass"]
                report_m_shield_end_journey_return_ode = brake_result_final_return["final_shield"]

                total_shield_lost_return = return_loss_accel + return_loss_coast + return_loss_brake
                correct_m_shield_end_journey_return = max(MIN_M_SHIELD_REMAINING, m_shield_initial_return - total_shield_lost_return)
                report_m_shield_end_journey_return = correct_m_shield_end_journey_return

                # Store final return results
                results['return']['v_start_brake'] = v_start_final_brake_return
                results['return']['t_coast'] = return_t_coast
                results['return']['d_coast'] = return_d_coast
                results['return']['loss_coast'] = return_loss_coast
                results['return']['m_shield_at_brake_start'] = return_m_shield_at_brake_start
                results['return']['m_total_at_brake_start'] = return_m_total_at_brake_start
                results['return']['K_drag_mag_final_brake'] = return_K_drag_mag_final_brake
                results['return']['t_brake'] = return_t_final_brake
                results['return']['d_brake'] = return_d_final_brake
                results['return']['fuel_used_brake'] = return_fuel_used_brake
                results['return']['loss_brake'] = return_loss_brake
                results['return']['m_total_end'] = report_m_total_end_journey_return
                results['return']['m_shield_end'] = report_m_shield_end_journey_return
                results['return']['total_shield_lost'] = total_shield_lost_return
                results['return']['warnings'] = warning_message_return

                # --- Final return distance check ---
                total_dist_ret = return_d_accel + return_d_coast + return_d_final_brake
                dist_err_ret = abs(total_dist_ret - D_TRAPPIST) / D_TRAPPIST if D_TRAPPIST > 0 else abs(total_dist_ret)
                print(f"         Final Return Dist Check: {total_dist_ret:.4e} m (Err: {dist_err_ret:.2e})")
                if dist_err_ret > 0.05:
                    results['warnings'].append(f"WARN_RET: Significant distance mismatch ({dist_err_ret*100:.2f}%)")

                # --- Set Return Success Flag ---
                results['return_success'] = True
                print("         Return Leg Calculation Successful.")

            except Exception as e_return:
                print(f"!!! Error during RETURN detailed trajectory calculation: {e_return}")
                # traceback.print_exc() # Optional
                results['warnings'].append(f"ERROR_RETURN_DETAIL: {type(e_return).__name__} - {e_return}")
                results['return_success'] = False # Ensure failure

        # --- Final Return ---
        print(f"DEBUG: Returning from detailed calc. outbound_success = {results.get('outbound_success')}, return_success = {results.get('return_success')}")
        return results # Return the complete results dictionary
    
    def _generate_summary_text(self, sim_results, optimal_params):
        """Generates the final summary text for the results box."""
        # Check if essential outbound results exist and were successful
        if not sim_results or 'outbound' not in sim_results or not sim_results.get('outbound_success'):
            warnings_list = []
            if sim_results and isinstance(sim_results.get('warnings'), list):
                 warnings_list.extend(sim_results['warnings'])
            # Check outbound specific warnings too
            if sim_results and isinstance(sim_results.get('outbound', {}).get('warnings'), str) and sim_results['outbound']['warnings']:
                 warnings_list.append(sim_results['outbound']['warnings'])

            warning_str = "\nWarnings/Errors:\n" + "\n".join(warnings_list) if warnings_list else ""
            # Add optimal params if available even on failure
            opt_param_str = ""
            if optimal_params:
                 fuel_total_kton = optimal_params.get('fuel_total', 0) / 1e6
                 magsail_kton = optimal_params.get('magsail_mass', 0) / 1e6
                 brake_frac = optimal_params.get('brake_fraction', 0)
                 opt_param_str = f"\n--- Optimal Parameters Found ---\n"
                 opt_param_str += f"Total Fuel (Per Leg): {fuel_total_kton:.4f} kTon\n"
                 opt_param_str += f"Magsail Mass: {magsail_kton:.4f} kTon\n"
                 opt_param_str += f"Braking Fuel Fraction: {brake_frac:.4f}\n"
                 if self.constants_for_plot:
                     sf_used = self.constants_for_plot.get('SHIELD_SAFETY_FACTOR', 'N/A')
                     opt_param_str += f"Shield Safety Factor Used: {sf_used:.2f}\n"

            return f"Simulation Failed (Outbound Calculation).{warning_str}{opt_param_str}"

        out_res = sim_results['outbound']
        out_time_total = out_res.get('t_accel', 0) + out_res.get('t_coast', 0) + out_res.get('t_brake', 0)
        years_out = out_time_total / SECS_PER_YEAR if SECS_PER_YEAR > 0 else 0
        v_max_c = out_res.get('v_max', 0) / C_LIGHT * 100 if C_LIGHT > 0 else 0
        m_final_out_kton = out_res.get('m_total_end', 0) / 1e6
        shield_final_out_kton = out_res.get('m_shield_end', 0) / 1e6
        shield_init_out_kton = out_res.get('m_shield_initial', 0) / 1e6
        shield_lost_out_kton = out_res.get('total_shield_lost', 0) / 1e6
        fuel_brake_out_kton = out_res.get('fuel_used_brake', 0) / 1e6

        summary = f"--- OPTIMAL SOLUTION SUMMARY ---\n"
        summary += f"[OUTBOUND LEG]\n"
        summary += f"Travel Time: {years_out:.4f} years\n"
        summary += f"  t_accel={out_res.get('t_accel', 0)/SECS_PER_YEAR:.3f} yr, "
        summary += f"t_coast={out_res.get('t_coast', 0)/SECS_PER_YEAR:.3f} yr, "
        summary += f"t_brake={out_res.get('t_brake', 0)/SECS_PER_YEAR:.3f} yr\n"
        summary += f"Max Velocity: {v_max_c:.4f} %c\n"
        summary += f"Initial Shield Mass: {shield_init_out_kton:.4f} kTon\n"
        summary += f"Total Shield Ablated: {shield_lost_out_kton:.4f} kTon\n"
        summary += f"Final Shield Mass: {shield_final_out_kton:.4f} kTon\n"
        summary += f"Final Total Mass: {m_final_out_kton:.4f} kTon\n"
        summary += f"Braking Fuel Used: {fuel_brake_out_kton:.4f} kTon\n"

        out_warnings = out_res.get('warnings', "")
        # Filter out non-critical warnings for summary display
        filtered_out_warn = [w.strip() for w in out_warnings.split('.') if "WARN" in w and "(No coast drag)" not in w and "CachePopWarn" not in w and "Used cached" not in w and w.strip()]
        if filtered_out_warn:
            summary += f"Outbound Warnings: {'. '.join(filtered_out_warn)}\n"

        if self.selected_mission_mode == '2':
            summary += "\n[RETURN LEG]\n"
            # Check if return leg was calculated and successful
            if sim_results.get('return_success') and 'return' in sim_results and sim_results['return']:
                 ret_res = sim_results['return']
                 ret_time_total = ret_res.get('t_accel', 0) + ret_res.get('t_coast', 0) + ret_res.get('t_brake', 0)
                 years_ret = ret_time_total / SECS_PER_YEAR if SECS_PER_YEAR > 0 else 0
                 total_years = years_out + years_ret
                 shield_init_ret_kton = ret_res.get('m_shield_initial', 0) / 1e6
                 shield_lost_ret_kton = ret_res.get('total_shield_lost', 0) / 1e6
                 shield_final_ret_kton = ret_res.get('m_shield_end', 0) / 1e6
                 m_final_ret_kton = ret_res.get('m_total_end', 0) / 1e6

                 summary += f"Travel Time: {years_ret:.4f} years\n"
                 # Add more return details as needed...
                 summary += f"Initial Shield Mass: {shield_init_ret_kton:.4f} kTon\n"
                 summary += f"Total Shield Ablated: {shield_lost_ret_kton:.4f} kTon\n"
                 summary += f"Final Shield Mass: {shield_final_ret_kton:.4f} kTon\n"
                 summary += f"Final Total Mass (End): {m_final_ret_kton:.4f} kTon\n"
                 summary += f"--------------------\n"
                 summary += f"TOTAL MISSION TIME: {total_years:.4f} years\n"
                 ret_warnings = ret_res.get('warnings', "")
                 filtered_ret_warn = [w.strip() for w in ret_warnings.split('.') if "WARN" in w and "(No coast drag ret)" not in w and "CachePopWarn" not in w and "Used cached" not in w and w.strip()]
                 if filtered_ret_warn:
                     summary += f"Return Warnings: {'. '.join(filtered_ret_warn)}\n"
            else:
                 summary += "Return trip calculation failed, not implemented, or aborted.\n"
                 # Try to extract specific return warnings if they exist
                 ret_warnings_str = ""
                 if 'return' in sim_results and isinstance(sim_results['return'].get('warnings'), str):
                     ret_warnings_str = sim_results['return']['warnings']
                 # Check general warnings too
                 if isinstance(sim_results.get('warnings'), list):
                      filtered_warnings = [w for w in sim_results['warnings'] if 'RETURN' in w.upper() or 'Shield exhausted' in w or 'not implemented' in w]
                      if filtered_warnings: ret_warnings_str += (" " + " ".join(filtered_warnings))

                 if ret_warnings_str.strip():
                      summary += f"Failure Warnings: {ret_warnings_str.strip()}\n"

        # Add optimal params to summary
        if optimal_params:
             fuel_factor = 2 if self.selected_mission_mode == '2' else 1
             fuel_total_kton = optimal_params.get('fuel_total', 0) / 1e6
             magsail_kton = optimal_params.get('magsail_mass', 0) / 1e6
             brake_frac = optimal_params.get('brake_fraction', 0)

             summary += "\n--- Optimal Parameters Used ---\n"
             summary += f"Total Fuel (Per Leg): {fuel_total_kton:.4f} kTon\n"
             summary += f"Total Fuel (Mission): {fuel_total_kton * fuel_factor:.4f} kTon\n"
             summary += f"Magsail Mass: {magsail_kton:.4f} kTon\n"
             summary += f"Braking Fuel Fraction: {brake_frac:.4f}\n"
             if self.constants_for_plot:
                 sf_used = self.constants_for_plot.get('SHIELD_SAFETY_FACTOR', 'N/A')
                 if sf_used != 'N/A': summary += f"Shield Safety Factor Used: {sf_used:.2f}\n"
        else:
             summary += "\n--- Optimal Parameters: Not Available ---\n"

        # Add any general calculation warnings if not already covered
        if sim_results and isinstance(sim_results.get('warnings'), list):
             general_warnings = [w for w in sim_results['warnings'] if "WARN_OUT" not in w and "RETURN" not in w.upper() and "not implemented" not in w]
             if general_warnings:
                  summary += "\nGeneral Warnings:\n" + "\n".join(general_warnings) + "\n"

        return summary


    # =============================================
    #      GUI UPDATE & ANIMATION CONTROL
    # =============================================
    def simulation_core_finished(self, success, error_message):
        """
        Called FROM MAIN THREAD after the simulation thread finishes via self.after().
        Updates the GUI based on success/failure and starts animation if successful.
        Manages the progress bar final state. Optionally restores global SF.
        """
        try:
            # --- Stop and Hide Progress Bar ---
            if self.progress_bar:
                self.progress_bar.stop()
                self.progress_bar.pack_forget() # Hide it

            print("--- GUI Thread: Simulation Core Finished ---")
            print(f"  Success: {success}")
            if error_message:
                 print(f"  Message: {error_message}")

            if success and self.plot_data:
                # --- Success Case ---
                self.set_status("Simulation complete. Starting animation...")

                # Marcamos la simulación como completada para habilitar los controles
                self.simulation_complete = True

                # Display summary results first
                self.results_text.config(state=tk.NORMAL)
                self.results_text.delete('1.0', tk.END)
                summary_text_final = self.sim_results_summary if self.sim_results_summary else "Simulation successful, but summary unavailable."
                # Optionally add detailed warnings if they exist and aren't in the main summary
                if self.sim_results_summary_data and isinstance(self.sim_results_summary_data.get('warnings'), list):
                     detail_warnings = self.sim_results_summary_data['warnings']
                     if detail_warnings and not any(warn in summary_text_final for warn in detail_warnings):
                          summary_text_final += "\n\nDetail Warnings:\n" + "\n".join(detail_warnings)

                self.results_text.insert(tk.END, summary_text_final)
                self.results_text.see(tk.END)
                self.results_text.config(state=tk.DISABLED)

                # Actualizamos el estado visual de los controles de la animación
                self._update_control_states()

                # Start the animation sequence
                # self.simulation_running remains True during animation
                self.start_animation()

            else:
                # --- Failure Case ---
                self.simulation_complete = False
                self.set_status(f"Failed: {error_message}" if error_message else "Error: Simulation Failed")

                # Display failure message/summary
                self.results_text.config(state=tk.NORMAL)
                self.results_text.delete('1.0', tk.END)
                self.results_text.insert(tk.END, self.sim_results_summary if self.sim_results_summary else f"Simulation Failed.\n{error_message}")
                self.results_text.see(tk.END)
                self.results_text.config(state=tk.DISABLED)

                # Re-enable run button on failure, ensure plot button is disabled
                self.run_button.config(state=tk.NORMAL)
                self._update_control_states()
                # Allow running again immediately on failure
                self.simulation_running = False

        except Exception as e_gui_update:
             # Handle potential errors during the GUI update itself
             print(f"!!! ERROR during simulation_core_finished GUI update: {e_gui_update}")
             traceback.print_exc()
             # Try to restore minimal GUI interaction
             self.set_status(f"GUI Update Error: {e_gui_update}")
             if hasattr(self, 'run_button'): self.run_button.config(state=tk.NORMAL)
             self.simulation_complete = False
             self._update_control_states()
             self.simulation_running = False # Allow retry even if GUI update failed

        finally:
            if hasattr(self, 'original_legacy_sf') and CORE_LOGIC_IMPORTED:
                try:
                    if hasattr(legacy, 'SHIELD_SAFETY_FACTOR'):
                        print(f"Attempting to restore legacy.SHIELD_SAFETY_FACTOR to {self.original_legacy_sf}")
                        legacy.SHIELD_SAFETY_FACTOR = self.original_legacy_sf
                    else:
                        print("WARN: legacy module no longer has SHIELD_SAFETY_FACTOR attribute during restoration.")
                    del self.original_legacy_sf
                except NameError:
                    print("WARN: 'legacy' module not accessible for SF restoration.")
                except Exception as e_restore:
                    print(f"Warning: Failed to restore legacy safety factor: {e_restore}")

    def start_animation(self):
        """Initializes and starts the animation sequence."""
        if not self.plot_data or not self.sim_results_summary_data: # Also check detailed data needed for phases
            print("Error: Cannot start animation, plot_data or detailed results missing.")
            self.animation_finished()
            return
        if not self.spaceship_item:
            print("Error: Spaceship canvas item not initialized.")
            self.animation_finished()
            return

        print("Starting Animation: Outbound Leg")
        self.current_step = 0
        self.current_leg = 'outbound'
        self.set_status("Animating Outbound...")

        self.canvas.update_idletasks()
        if self.canvas_width <=1 : self.init_canvas() # Redraw if needed

        # Reset spaceship position and state
        ss_height = max(8, int(self.canvas_height * 0.04))
        ss_width = ss_height * 1.8
        ship_points_start = [
             self.path_start_x + ss_height*0.2, self.canvas_height // 2,
             self.path_start_x - ss_width, self.canvas_height // 2 - ss_height,
             self.path_start_x - ss_width*0.7, self.canvas_height // 2,
             self.path_start_x - ss_width, self.canvas_height // 2 + ss_height,
        ]
        try:
            self.canvas.coords(self.spaceship_item, *ship_points_start)
            self.canvas.itemconfigure(self.spaceship_item, state=tk.NORMAL, fill='cyan')
            self.canvas.lift(self.spaceship_item)
        except tk.TclError as e:
            print(f"Error configuring spaceship item at animation start: {e}")
            self.animation_finished()
            return

        # Start the animation loop using the current slider value
        first_delay_ms = self.animation_speed_var.get()
        first_delay_ms = max(1, first_delay_ms) # Ensure minimum delay
        self.anim_job = self.after(first_delay_ms, self.update_animation)


    def update_animation(self):
        """Recursive function to update animation frame."""
        if not self.simulation_running or not self.plot_data or not self.spaceship_item or not self.sim_results_summary_data:
            if self.anim_job: self.after_cancel(self.anim_job)
            self.anim_job = None
            return # Exit if state becomes invalid

        try:
            # --- Select data for the current leg ---
            if self.current_leg == 'outbound':
                if 't' not in self.plot_data: raise KeyError("Missing 't' in plot_data")
                time_data = self.plot_data['t']
                dist_data = self.plot_data['x']
                vel_data = self.plot_data['v']
                mass_data = self.plot_data['m']
                shield_data = self.plot_data['shield']
                sim_results_leg = self.sim_results_summary_data.get('outbound',{})
                t_accel_end = sim_results_leg.get('t_accel', 0)
                t_coast_end = t_accel_end + sim_results_leg.get('t_coast', 0)
                total_sim_time_leg = time_data[-1] if len(time_data) > 0 else 0
                time_offset = 0
                start_x, end_x = self.path_start_x, self.path_end_x
                ship_orientation = 'right'

            elif self.current_leg == 'return':
                if 't_return' not in self.plot_data or len(self.plot_data['t_return']) == 0:
                    print("Return leg data missing, finishing animation.")
                    self.animation_finished(); return
                time_data = self.plot_data['t_return']
                dist_data = self.plot_data['x_return']
                vel_data = self.plot_data['v_return']
                mass_data = self.plot_data['m_return']
                shield_data = self.plot_data['shield_return']
                if 't' not in self.plot_data or self.plot_data['t'].size == 0:
                    print("WARN: Outbound time data missing or empty for return leg offset. Setting offset to 0.")
                    time_offset = 0
                else:
                    time_offset = self.plot_data['t'][-1] # Get end time of outbound leg
                
                sim_results_leg = self.sim_results_summary_data.get('return',{})
                t_accel_end = sim_results_leg.get('t_accel', 0)
                t_coast_end = t_accel_end + sim_results_leg.get('t_coast', 0)
                total_sim_time_leg = time_data[-1] - time_offset if len(time_data) > 0 else 0
                start_x, end_x = self.path_end_x, self.path_start_x
                ship_orientation = 'left'
            else:
                 self.animation_finished(); return

            if total_sim_time_leg <= 0:
                 print(f"Warning: Zero duration for animation leg '{self.current_leg}'. Finishing.")
                 self.animation_finished(); return

            # --- Calculate progress and interpolate ---
            current_sim_time_fraction = self.current_step / self.animation_steps
            current_sim_time_in_leg = current_sim_time_fraction * total_sim_time_leg
            current_abs_sim_time = time_offset + current_sim_time_in_leg
            interp_time = np.clip(current_abs_sim_time, time_data[0], time_data[-1])

            current_dist = np.interp(interp_time, time_data, dist_data)
            current_vel = np.interp(interp_time, time_data, vel_data)
            current_mass = np.interp(interp_time, time_data, mass_data)
            current_shield = np.interp(interp_time, time_data, shield_data)

            # --- Determine Phase ---
            phase = "Braking" # Default to last phase
            if current_sim_time_in_leg <= t_accel_end: phase = "Acceleration"
            elif current_sim_time_in_leg <= t_coast_end: phase = "Coasting"

            # --- Update Parameter Labels ---
            self.param_vars["time"].set(f"{current_abs_sim_time / SECS_PER_YEAR:.3f}")
            display_dist_ly = current_dist / (C_LIGHT * SECS_PER_YEAR) if self.current_leg == 'outbound' else TARGET_DIST_LY - (current_dist / (C_LIGHT * SECS_PER_YEAR))
            self.param_vars["distance"].set(f"{max(0.0, display_dist_ly):.3f}")
            self.param_vars["velocity"].set(f"{current_vel / C_LIGHT * 100:.3f}")
            self.param_vars["mass"].set(f"{current_mass / 1e6:.3f}")
            self.param_vars["shield"].set(f"{max(current_shield, MIN_M_SHIELD_REMAINING) / 1e6:.4f}")
            self.param_vars["phase"].set(phase)

            # --- Cost estimate (based on current mass budget) ---
            # Approximate: assume current mass split is proportional to optimal
            # This gives a running estimate as the ship loses fuel/shield.
            try:
                out = self.sim_results_summary_data.get('outbound', {})
                m_fuel_total = out.get('m_fuel_total', 0)
                m_shield_initial = out.get('m_shield_initial', 0)
                m_magsail = out.get('m_magsail_mass', 0)
                if m_fuel_total > 0:
                    # Fuel burned so far (approx from velocity profile)
                    fuel_fraction = 1.0 - (current_mass - M_BASE - m_magsail) / m_fuel_total
                    fuel_fraction = max(0.0, min(1.0, fuel_fraction))
                    cost_fuel = m_fuel_total * fuel_fraction * COST_PER_KG_FUEL_USD
                    cost_shield = m_shield_initial * COST_PER_KG_SHIELD_USD
                    cost_magsail = m_magsail * COST_PER_KG_MAGSAIL_USD
                    cost_payload = M_PAYLOAD * COST_PER_KG_PAYLOAD_USD
                    cost_structure = M_STRUCTURE * COST_PER_KG_STRUCTURE_USD
                    cost_hw = cost_payload + cost_structure + cost_shield + cost_magsail + cost_fuel
                    # Launch cost proportional to mass launched (constant)
                    launch_mass = M_BASE + m_shield_initial + m_magsail + m_fuel_total
                    cost_launch = launch_mass * COST_PER_KG_LAUNCH_USD
                    self.param_vars["cost_hw"].set(f"{(cost_hw + cost_launch) / 1e9:.1f}")
                    self.param_vars["cost_total"].set(f"{(cost_hw + cost_launch + 20e12) / 1e12:.2f}")
                else:
                    self.param_vars["cost_hw"].set("--")
                    self.param_vars["cost_total"].set("--")
            except Exception:
                self.param_vars["cost_hw"].set("--")
                self.param_vars["cost_total"].set("--")

            # --- Update Canvas ---
            if D_TRAPPIST <= 0: travel_fraction = 0.0
            else: travel_fraction = current_dist / D_TRAPPIST
            travel_fraction = np.clip(travel_fraction, 0.0, 1.0)

            canvas_x = start_x + travel_fraction * (end_x - start_x)
            canvas_y = self.canvas_height // 2

            ss_height = max(8, int(self.canvas_height * 0.04))
            ss_width = ss_height * 1.8
            if ship_orientation == 'right':
                 ship_points = [ canvas_x + ss_height*0.2, canvas_y, canvas_x - ss_width, canvas_y - ss_height,
                                 canvas_x - ss_width*0.7, canvas_y, canvas_x - ss_width, canvas_y + ss_height]
            else: # 'left'
                 ship_points = [ canvas_x - ss_height*0.2, canvas_y, canvas_x + ss_width, canvas_y - ss_height,
                                 canvas_x + ss_width*0.7, canvas_y, canvas_x + ss_width, canvas_y + ss_height]

            self.canvas.coords(self.spaceship_item, *ship_points)
            ship_color = "red" if phase == "Braking" else "yellow" if phase == "Acceleration" else "cyan"
            self.canvas.itemconfigure(self.spaceship_item, fill=ship_color)

            # --- Schedule Next Step ---
            self.current_step += 1
            if self.current_step <= self.animation_steps:
                current_delay_ms = self.animation_speed_var.get()
                current_delay_ms = max(1, current_delay_ms)
                self.anim_job = self.after(current_delay_ms, self.update_animation)
            else: # Current leg finished
                if self.current_leg == 'outbound' and self.selected_mission_mode == '2' and self.sim_results_summary_data.get('return_success', False) and 't_return' in self.plot_data and len(self.plot_data['t_return']) > 0:
                    print("Transitioning Animation: Return Leg")
                    self.current_leg = 'return'
                    self.current_step = 0
                    self.set_status("Animating Return...")
                    current_delay_ms = self.animation_speed_var.get()
                    current_delay_ms = max(1, current_delay_ms)
                    self.anim_job = self.after(current_delay_ms, self.update_animation)
                else:
                    self.animation_finished() # Finished one-way or return leg

        except (KeyError, AttributeError, IndexError, ValueError, tk.TclError, np.core._exceptions._UFuncNoLoopError) as e: # Catch more potential errors
             print(f"Error during animation update (Step {self.current_step}, Leg {self.current_leg}): {type(e).__name__} - {e}")
             traceback.print_exc()
             self.animation_finished() # Stop animation on error
             # Optionally show error message to user
             # messagebox.showerror("Animation Error", f"An error occurred during animation:\n{e}")
        except Exception as e: # Catch any other unexpected error
            print(f"Unexpected error during animation update: {type(e).__name__} - {e}")
            traceback.print_exc()
            self.animation_finished()


    def toggle_animation(self):
        """Toggle play/pause of the animation."""
        if self.anim_job is not None:
            # Currently running — pause
            self.after_cancel(self.anim_job)
            self.anim_job = None
            self.play_button.config(text="▶ Play")
            self.set_status("Paused")
            return

        # Not running — start/resume
        if not self.plot_data or not self.sim_results_summary_data:
            self.set_status("No data to animate — run a simulation first")
            return

        # Asegurar que simulation_running esté activo
        self.simulation_running = True
        self.play_button.config(text="⏸ Pause")
        self.set_status("Animating...")

        # Make spaceship visible
        try:
            self.canvas.update_idletasks()
            self.canvas.itemconfigure(self.spaceship_item, state=tk.NORMAL)
            self.canvas.lift(self.spaceship_item)
        except tk.TclError:
            pass

        delay = max(1, self.animation_speed_var.get())
        self.anim_job = self.after(delay, self.update_animation)

    def reset_animation(self):
        """Reset animation to the start."""
        if self.anim_job:
            self.after_cancel(self.anim_job)
            self.anim_job = None
        # Asegurar que simulation_running esté activo para que update_animation no cancele
        self.simulation_running = True
        self.paused = False
        self.play_button.config(text="▶ Play")
        self.current_step = 0
        self.current_leg = 'outbound'
        # Reset parameter labels
        for key in self.param_vars:
            self.param_vars[key].set("--")
        # Reset spaceship position
        if self.spaceship_item:
            try:
                self.canvas.update_idletasks()
                self.init_canvas()
            except Exception:
                path_y = self.canvas_height // 2
                ss_height = max(8, int(self.canvas_height * 0.04))
                ss_width = ss_height * 1.8
                ship_points = [
                    self.path_start_x + ss_height * 0.2, path_y,
                    self.path_start_x - ss_width, path_y - ss_height,
                    self.path_start_x - ss_width * 0.7, path_y,
                    self.path_start_x - ss_width, path_y + ss_height,
                ]
                try:
                    self.canvas.coords(self.spaceship_item, *ship_points)
                except tk.TclError:
                    pass
            try:
                self.canvas.itemconfigure(self.spaceship_item, state=tk.NORMAL, fill='cyan')
                self.canvas.lift(self.spaceship_item)
            except tk.TclError:
                pass
        self.set_status("Reset — press Play to start")

    def animation_finished(self):
        """Cleans up after the animation completes or is stopped."""
        print("Animation finished.")
        if self.anim_job:
            self.after_cancel(self.anim_job)
            self.anim_job = None
        # Restaurar botón a "Play" para permitir reinicio
        self.play_button.config(text="▶ Play")
        self.simulation_running = True  # Mantener activo para permitir replay
        self.set_status("Finished — press Play to replay or Reset to restart")

        # Ensure final parameter values are displayed if data exists
        if self.plot_data:
             try:
                 # Select last data point based on the leg that just finished
                 if self.current_leg == 'return' and 't_return' in self.plot_data and len(self.plot_data['t_return']) > 0 :
                     final_time = self.plot_data['t_return'][-1]
                     final_dist_sim = self.plot_data['x_return'][-1] # Dist from Trappist
                     final_vel = self.plot_data['v_return'][-1]
                     final_mass = self.plot_data['m_return'][-1]
                     final_shield = self.plot_data['shield_return'][-1]
                     final_dist_ly = TARGET_DIST_LY - (final_dist_sim / (C_LIGHT * SECS_PER_YEAR)) # Dist from Earth
                     final_phase = "Arrival (Earth)"
                 elif 't' in self.plot_data and len(self.plot_data['t']) > 0: # Use outbound if return wasn't run or failed
                     final_time = self.plot_data['t'][-1]
                     final_dist_sim = self.plot_data['x'][-1] # Dist from Earth
                     final_vel = self.plot_data['v'][-1]
                     final_mass = self.plot_data['m'][-1]
                     final_shield = self.plot_data['shield'][-1]
                     final_dist_ly = final_dist_sim / (C_LIGHT * SECS_PER_YEAR) # Dist from Earth
                     final_phase = "Arrival (TRAPPIST)"
                 else:
                     final_time, final_dist_ly, final_vel, final_mass, final_shield, final_phase = (0,0,0,0,0,"--") # Fallback

                 self.param_vars["time"].set(f"{final_time / SECS_PER_YEAR:.3f}")
                 self.param_vars["distance"].set(f"{max(0.0, final_dist_ly):.3f}")
                 self.param_vars["velocity"].set(f"{final_vel / C_LIGHT * 100:.3f}")
                 self.param_vars["mass"].set(f"{final_mass / 1e6:.3f}")
                 self.param_vars["shield"].set(f"{max(final_shield, MIN_M_SHIELD_REMAINING) / 1e6:.4f}")
                 self.param_vars["phase"].set(final_phase)
             except Exception as e:
                 print(f"Warning: Could not set final parameter labels - {e}")


        # Final state: Re-enable Run button, Plot button enabled if successful run
        self.run_button.config(state=tk.NORMAL)
        if self.plot_data and SCIPY_MATPLOTLIB_AVAILABLE:
             self.plot_button.config(state=tk.NORMAL)
        else:
             self.plot_button.config(state=tk.DISABLED)

        self.simulation_running = False # Allow new simulation run


    # =============================================
    #           PLOTTING
    # =============================================
    def show_matplotlib_plots(self):
        """
        Calls the core create_plots function to display detailed
        Matplotlib graphs in a separate window.
        """
        print("Attempting to show Matplotlib plots...")

        if not SCIPY_MATPLOTLIB_AVAILABLE:
            messagebox.showerror("Missing Libraries", "Matplotlib/SciPy are not available.\nCannot display detailed plots.")
            print("Error: Matplotlib/SciPy plotting disabled.")
            return

        if not self.plot_data or not self.constants_for_plot or not self.optimal_params:
            messagebox.showinfo("No Data", "No valid simulation data available to plot.\nPlease run a successful simulation first.")
            print("Error: Plot data, constants, or optimal params missing.")
            return

        if not callable(create_plots):
             messagebox.showerror("Error", "Core plotting function ('create_plots') is missing or invalid.")
             print("Error: create_plots function not available.")
             return

        self.set_status("Generating detailed plots...")
        try:
             # Call the imported function, passing the necessary data
             # Ensure create_plots accepts these arguments in legacy.py
             create_plots(self.plot_data, self.constants_for_plot, self.selected_mission_mode)
             # plt.show() is likely called within create_plots, which blocks.
             self.set_status("Finished (Plots shown)") # Status after plot window closed
             print("Matplotlib plots displayed successfully.")

        except Exception as e:
             error_message = f"Failed to generate Matplotlib plots: {type(e).__name__} - {e}"
             print(f"ERROR: {error_message}")
             traceback.print_exc()
             messagebox.showerror("Plotting Error", error_message)
             self.set_status("Error generating plots")

# ==============================================================================
# --- Main Execution Block ---
# ==============================================================================
if __name__ == "__main__":

    print("Starting Interstellar Simulation GUI...")

    # --- Pre-GUI Setup / Verify Bounds ---
    if CORE_LOGIC_IMPORTED:
        try:
            print("Verifying GUI bounds...")
            _MAX_M_MAGSAIL_GEOM_MAIN = 2 * np.pi * R_COIL_MAX_PHYSICAL * LINEAR_DENSITY
            _MAX_M_MAGSAIL_OPTIMIZATION_MAIN = min(MAX_M_MAGSAIL_OVERALL, _MAX_M_MAGSAIL_GEOM_MAIN)
            _MAX_M_MAGSAIL_OPTIMIZATION_MAIN = max(100.0, _MAX_M_MAGSAIL_OPTIMIZATION_MAIN)

            if 'GUI_BOUNDS' in globals() and isinstance(GUI_BOUNDS, list) and len(GUI_BOUNDS) >= 3:
                 GUI_BOUNDS[0] = (GUI_BOUNDS[0][0], MAX_M_FUEL)
                 GUI_BOUNDS[1] = (100, _MAX_M_MAGSAIL_OPTIMIZATION_MAIN)
                 GUI_BOUNDS[2] = (GUI_BOUNDS[2][0], MAX_FUEL_BRAKE_FRACTION) # Ensure brake fraction is also correct
                 print(f"  GUI Bounds Verified/Set:")
                 print(f"    Fuel: {GUI_BOUNDS[0]}")
                 print(f"    Magsail: {GUI_BOUNDS[1]}")
                 print(f"    Brake Frac: {GUI_BOUNDS[2]}")
            else:
                 print("  Warning: Could not verify/update GUI_BOUNDS structure.")

        except NameError as ne:
             print(f"  Warning: Could not recalculate bounds before GUI start - missing constant: {ne}")
        except Exception as e_bounds_main:
             print(f"  Warning: Error calculating bounds before GUI start: {e_bounds_main}")
    else:
         print("Warning: Core logic not imported, using placeholder bounds.")

    # --- Create and Run the Application ---
    try:
        app = SimulationApp()
        app.mainloop()
    except Exception as e_gui:
        print(f"\n!!! FATAL GUI ERROR !!!")
        print(f"An unexpected error occurred: {type(e_gui).__name__} - {e_gui}")
        traceback.print_exc()
        try:
            root = tk.Tk(); root.withdraw()
            messagebox.showerror("Fatal GUI Error", f"An critical error occurred:\n{e_gui}\n\nSee console for details.")
            root.destroy()
        except: pass # Ignore if even messagebox fails

    print("\n--- Simulation GUI Closed ---")