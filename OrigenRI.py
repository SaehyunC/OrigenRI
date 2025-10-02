"""
OrigenRI - Radioisotope Production Fast Scan Module
A Python interface for quick estimation of RI production using SCALE/ORIGEN
"""

import os
import re
import json
import subprocess
import warnings
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Union, Tuple
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pprint import pprint

try:
    import numpy as np
    import pandas as pd
    import scipy
    import matplotlib.pyplot as plt
except ImportError as e:
    print(f"Required package missing: {e}")
    print("Please install required packages using:")
    print("pip install numpy pandas matplotlib")
    raise

class Target:
    """Target material configuration for RI production"""
    
    def __init__(self):
        self._unit = 'GRAMS'
        self._volume = 1.0  # cc
        self._materials = {}
        
    def unit(self, unit_type: str):
        """Set the unit type for target materials
        
        Parameters
        ----------
        unit_type : str
            Unit type ('GRAMS', 'MOLES', 'GPERCC')
        default : 'GRAMS'
        """
        unit_type = unit_type.upper()
        if unit_type not in ['GRAMS', 'MOLES', 'GPERCC']:
            raise ValueError(f"Invalid unit type: {unit_type}")
        self._unit = unit_type
        
    def volume(self, vol: float):
        """Set the target volume in cc
        
        Parameters
        ----------
        vol : float
            Volume in cubic centimeters
        default : 1.0 cc
        """
        if vol <= 0:
            raise ValueError("Volume must be positive")
        self._volume = vol
        
    def add(self, isotope: str, amount: float):
        """Add target material
        
        Parameters
        ----------
        isotope : str
            Isotope name (e.g., 'Mo-98', 'Tc-99m')
        amount : float
            Amount in specified units
        """
        self._materials[isotope] = amount
        
    def clear(self):
        """Clear all target materials"""
        self._materials.clear()

    def get_targets(self) -> List[str]:
        """Get all target materials"""
        return list(self._materials.keys())

    def get_materials(self) -> Dict[str, float]:
        """Get all target materials"""
        return self._materials.copy()
    
    def get_unit_n_vol(self) -> Tuple[str, float]:
        """Get all target materials"""
        return self._unit, self._volume


class Product:
    """Product (RI) configuration"""
    
    def __init__(self):
        self._products = []

        # Map element symbol to atomic number
        self.element_z = {
                'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
                'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
                'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
                'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
                'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
                'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43,
                'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
                'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57,
                'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64,
                'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,  
                'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78,
                'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85,
                'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92,
                'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99,
                'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103
            }
        
    def add(self, isotope: str):
        """Add product isotope to track
        
        Parameters
        ----------
        isotope : str
            Product isotope name (e.g., 'Mo-99', 'I-131')
        """
        if isotope not in self._products:
            self._products.append(isotope)
            
    def clear(self):
        """Clear all products"""
        self._products.clear()
        
    def get_products(self) -> List[str]:
        """Get all product isotopes"""
        return self._products.copy()

    def get_product_as_idform(self) -> Dict[str, str]:
        """
        Get all product isotopes in ID format (e.g., '30042099' for Mo-99)
            idform='{:S}{:I}{:ZZZ}{:AAA}'
            {:S} - sublib integer
            {:I} - isomeric state integer
            {:ZZZ} - up to 3 digits of atomic number (also Z, ZZ)
            {:AAA} - up to 3 digits of mass number (also A, AA)
        """
        id_form = {}
        for isotope in self._products:
            match = re.match(r'([A-Za-z]+)-(\d+)([mMgG]?)', isotope)
            if not match:
                raise ValueError(f"Invalid isotope format: {isotope}")
                
            element, mass_str, isomer = match.groups()
            mass = int(mass_str)
            isomeric_state = 1 if isomer.lower() == 'm' else 0

            # Map element symbol to atomic number
            if element not in self.element_z:
                raise ValueError(f"Unknown element symbol: {element}")
            atomic_number = self.element_z[element]
            # sublib integer is not included as all integer - such as 0,1,2,3 - should be summed up.
            id_str = f"{isomeric_state}{atomic_number:03d}{mass:03d}"
            id_form[isotope] = id_str

        return id_form


class Reactor:
    """Nuclear reactor configuration with integrated operation parameters"""
    
    def __init__(self):
        # Default reactor type
        self._type = 'PWR'
        
        # Reactor physics parameters
        self._power = None
        self._enrichment = None
        self._moderator_density = None
        self._library = None
        
        # Operation parameters
        self._cycle_length = None
        self._substeps_type = None
        self._substeps = None
        self._num_cycles = None
        self._shutdown_time = None
        self._cooling_time = None
        self._cooling_steps_type = None
        self._cooling_steps = None
        
        # Comprehensive default parameters for each reactor type
        self._defaults = {
            'PWR': {
                # Reactor physics
                'power': 40.0,               # MWth/ITHM
                'enrichment': 4.0,            # wt% U-235
                'moderator_density': 0.71,    # g/cc
                'library': 'w17x17_ofa',      # SCALE library
                # Operation parameters
                'cycle_length': 500,          # days
                'substeps_type': 'lin',       # linear stepping
                'substeps': 50,               # number of substeps
                'num_cycles': 3,              # number of cycles
                'shutdown_time': 30,          # days between cycles
                'shutdown_steps_type': 'log',  # log shutdown steps
                'shutdown_steps': 10,          # days between cycles
                'cooling_time': 365,          # days after irradiation
                'cooling_steps_type': 'log',  # log cooling steps
                'cooling_steps': 50           # number of cooling steps
            },
            'CANDU': {
                # Reactor physics
                'power': 19.564,              # MWth/ITHM (typical CANDU-6)
                'enrichment': 0.711,          # wt% U-235 (natural uranium)
                'moderator_density': 0.8360,  # g/cc (D2O)
                'library': 'candu37',         # SCALE library for 37-element bundle
                # Operation parameters
                'cycle_length': 180,          # days (shorter due to online refueling)
                'substeps_type': 'lin',       # linear stepping
                'substeps': 18,               # fewer substeps for shorter cycle
                'num_cycles': 1,              # typically single cycle analysis
                'shutdown_time': 0,           # days (online refueling)
                'shutdown_steps_type': 'log',  # log shutdown steps
                'shutdown_steps': 4,          # no shutdown period
                'cooling_time': 365,          # days after discharge
                'cooling_steps_type': 'log',  # log cooling steps
                'cooling_steps': 50           # number of cooling steps
            }
        }
        
        # Initialize with PWR defaults
        self._apply_defaults('PWR')
        
    def _apply_defaults(self, reactor_type: str):
        """Apply default values for specified reactor type"""
        reactor_type = reactor_type.upper()
        if reactor_type not in self._defaults:
            raise ValueError(f"Unknown reactor type: {reactor_type}")
            
        defaults = self._defaults[reactor_type]
        
        # Apply all defaults
        self._type = reactor_type
        self._power = defaults['power']
        self._enrichment = defaults['enrichment']
        self._moderator_density = defaults['moderator_density']
        self._library = defaults['library']
        self._cycle_length = defaults['cycle_length']
        self._substeps_type = defaults['substeps_type']
        self._substeps = defaults['substeps']
        self._num_cycles = defaults['num_cycles']
        self._shutdown_time = defaults['shutdown_time']
        self._shutdown_steps_type = defaults['shutdown_steps_type']
        self._shutdown_steps = defaults['shutdown_steps']
        self._cooling_time = defaults['cooling_time']
        self._cooling_steps_type = defaults['cooling_steps_type']
        self._cooling_steps = defaults['cooling_steps']
        
    def set_type(self, reactor_type: str):
        """Set reactor type and apply all default parameters
        
        Parameters
        ----------
        reactor_type : str
            Reactor type ('PWR', 'CANDU')
        """
        reactor_type = reactor_type.upper()
        self._apply_defaults(reactor_type)
        print(f"Reactor type set to {reactor_type} with default parameters:")
        pprint(self.get_config())
        
    # Individual setters for customization after type selection
    def set_power(self, power: float):
        """Set reactor power (MWth/ITHM)"""
        if power <= 0:
            raise ValueError("Power must be positive")
        self._power = power
        
    def set_enrichment(self, enrichment: float):
        """Set U-235 enrichment (wt%)"""
        if not 0.5 <= enrichment <= 8.5:
            raise ValueError("Enrichment must be between 0.5 and 8.5 wt%")
        if self._type == 'CANDU' and enrichment != 0.711:
            warnings.warn("CANDU typically uses natural uranium (0.711 wt%)")
        self._enrichment = enrichment

    def set_moderator_density(self, density: float):
        """Set moderator density (g/cc)"""
        raise ValueError("Moderator density cannot be changed from default")
        
    def set_cycle_length(self, days: float):
        """Set cycle length in days"""
        if days <= 0:
            raise ValueError("Cycle length must be positive")
        self._cycle_length = days
        
    def set_substeps(self, step_type: str, num: int):
        """Set substeps configuration
        
        Parameters
        ----------
        step_type : str
            Step type ('lin' for linear, 'log' for logarithmic)
        num : int
            Number of substeps
        """
        if step_type not in ['lin', 'log']:
            raise ValueError("Step type must be 'lin' or 'log'")
        if num < 4:
            raise ValueError("Number of substeps must be at least 4")
        self._substeps_type = step_type
        self._substeps = num
        
    def set_num_cycles(self, num: int):
        """Set number of cycles"""
        if num < 1:
            raise ValueError("Number of cycles must be at least 1")
        self._num_cycles = num
        
    def set_shutdown_time(self, days: float):
        """Set shutdown time between cycles in days"""
        if days < 0:
            raise ValueError("Shutdown time cannot be negative")
        self._shutdown_time = days

    def set_shutdown_steps(self, step_type: str, num: int):
        """Set shutdown steps configuration
        
        Parameters
        ----------
        step_type : str
            Step type ('lin' for linear, 'log' for logarithmic)
        num : int
            Number of substeps
        """
        if step_type not in ['lin', 'log']:
            raise ValueError("Step type must be 'lin' or 'log'")
        if num < 4:
            raise ValueError("Number of shutdown steps must be at least 4")
        self._shutdown_steps_type = step_type
        self._shutdown_steps = num
    
    def set_cooling_time(self, days: float):
        """Set cooling time after irradiation in days"""
        if days < 0:
            raise ValueError("Cooling time cannot be negative")
        self._cooling_time = days
        
    def set_cooling_steps(self, step_type: str, num: int):
        """Set cooling steps configuration
                
        Parameters
        ----------
        step_type : str
            Step type ('lin' for linear, 'log' for logarithmic)
        num : int
            Number of substeps
        """
        if step_type not in ['lin', 'log']:
            raise ValueError("Step type must be 'lin' or 'log'")
        if num < 4:
            raise ValueError("Number of cooling steps must be at least 4")
        self._cooling_steps_type = step_type
        self._cooling_steps = num
        
    def get_config(self) -> Dict:
        """Get complete reactor and operation configuration"""
        return {
            # Reactor physics
            'type': self._type,
            'power': self._power,
            'enrichment': self._enrichment,
            'moderator_density': self._moderator_density,
            'library': self._library,
            # Operation parameters
            'cycle_length': self._cycle_length,
            'substeps_type': self._substeps_type,
            'substeps': self._substeps,
            'num_cycles': self._num_cycles,
            'shutdown_time': self._shutdown_time,
            'shutdown_steps_type': self._shutdown_steps_type,
            'shutdown_steps': self._shutdown_steps,
            'cooling_time': self._cooling_time,
            'cooling_steps_type': self._cooling_steps_type,
            'cooling_steps': self._cooling_steps
        }

    def validate_config(self) -> bool:
        """Validate reactor configuration completeness"""
        required_params = [
            self._power, self._enrichment, self._moderator_density,
            self._library, self._cycle_length, self._substeps,
            self._num_cycles, self._cooling_time, self._cooling_steps
        ]
        return all(param is not None for param in required_params)

class Results:
    """Results storage and visualization"""
    def __init__(self):
        self.data = None
        self._job_name = None
        self._time_points = {}
        self._flux_values = {}
        self._products = {}
        self._time_units = 'day'  # Default units
        self._product_unit = 'curi'  # Default units

    def import_json(self, file_path: str):
        """Import results from JSON file"""
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, 'r') as f:
            df = pd.read_json(f)
        self.store(df)
        
    def store(self, df: pd.DataFrame):
        """Store results data"""
        self.data = df
        self._job_name = df.get("job_name", None)
        self._time_points = df.get("time", None)
        self._flux_values = df.get("neutron_flux", None)
        self._products = df.get("products", None)
            
    def set_units(self, units: str):
        """Set display units for results"""
        valid_units = ['gram', 'mole', 'becq', 'curi', 'atom',
                       'gpercc', 'molepercc', 'becqpercc', 'curipercc', 'atompercc']
        if units not in valid_units:
            raise ValueError(f"Invalid units. Choose from: {valid_units}")
        self._product_unit = units

    def set_times(self, times: str):
        """Set display units for time points"""
        valid_units = ['second', 'minute', 'hour', 'day', 'year']
        if times not in valid_units:
            raise ValueError(f"Invalid time unit. Choose from: {valid_units}")
        self._time_units = times

    def plot(self, *isotopes, figsize=(12, 8), save_path=None, 
             x_scale='linear', y_scale='log', combined=True, 
             show_max=True, dpi=300, grid=True):
        """Plot isotope production over time with enhanced visualization options
        
        Parameters
        ----------
        isotopes : str
            Isotope names to plot. If none specified, plots all available isotopes
        figsize : tuple
            Figure size (width, height)
        save_path : str, optional
            Path to save the figure
        x_scale : str
            X-axis scale ('linear' or 'log')
        y_scale : str  
            Y-axis scale ('linear' or 'log')
        combined : bool
            If True, plot all isotopes on single plot. If False, separate subplots
        show_max : bool
            If True and combined=False, mark maximum points with stars
        dpi : int
            Figure DPI for saving
        grid : bool
            Show grid lines
        """
        if self.data is None:
            raise ValueError("No results to plot. Run scan() first.")
            
        # Get isotopes to plot
        if not isotopes:
            isotopes = list(self._products.keys()) if self._products else []
        
        if not isotopes:
            raise ValueError("No isotopes specified and no products found in results")
            
        # Get time and product data
        if not self._time_points or self._time_units not in self._time_points:
            raise ValueError(f"Time data not available for unit: {self._time_units}")
            
        time_data = self._time_points[self._time_units]
        
        # Validate isotopes exist in products
        available_isotopes = [iso for iso in isotopes if iso in self._products]
        if not available_isotopes:
            raise ValueError(f"None of the specified isotopes found in results: {isotopes}")
            
        if len(available_isotopes) < len(isotopes):
            missing = set(isotopes) - set(available_isotopes)
            print(f"Warning: Isotopes not found in results: {missing}")
            
        isotopes = available_isotopes
        
        # Set up plotting
        plt.style.use('default')
        colors = plt.cm.tab10(np.linspace(0, 1, len(isotopes)))
        
        if combined:
            # Single plot with all isotopes
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            
            for idx, isotope in enumerate(isotopes):
                if isotope in self._products and self._product_unit in self._products[isotope]:
                    y_data = self._products[isotope][self._product_unit]
                    
                    # Filter out zero/negative values for log scale
                    if y_scale == 'log':
                        mask = np.array(y_data) > 0
                        x_plot = np.array(time_data)[mask]
                        y_plot = np.array(y_data)[mask]
                    else:
                        x_plot = time_data
                        y_plot = y_data
                        
                    if len(y_plot) > 0:
                        ax.plot(x_plot, y_plot, marker='o', linewidth=2, markersize=4, 
                               color=colors[idx], label=isotope, alpha=0.8)
                        
                        # Mark maximum point
                        if show_max and len(y_plot) > 0:
                            max_idx = np.argmax(y_plot)
                            ax.plot(x_plot[max_idx], y_plot[max_idx], marker='*', 
                                   markersize=12, color=colors[idx], markeredgecolor='black',
                                   markeredgewidth=1, zorder=5)
            
            # Customize single plot
            ax.set_xlabel(f'Time ({self._time_units})', fontsize=12)
            ax.set_ylabel(f'Amount ({self._product_unit})', fontsize=12)
            ax.set_title(f'Radioisotope Production Profile\n{self._job_name}', 
                        fontsize=14, fontweight='bold')
            ax.set_xscale(x_scale)
            ax.set_yscale(y_scale)
            
            if grid:
                ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            plt.tight_layout()
            
        else:
            # Separate subplots for each isotope
            num_isotopes = len(isotopes)
            ncols = min(2, num_isotopes)
            nrows = (num_isotopes + ncols - 1) // ncols
            
            fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
            fig.suptitle(f'Radioisotope Production Profiles\n{self._job_name}', 
                        fontsize=16, fontweight='bold')
            
            for idx, isotope in enumerate(isotopes):
                row = idx // ncols
                col = idx % ncols
                ax = axes[row, col]
                
                if isotope in self._products and self._product_unit in self._products[isotope]:
                    y_data = self._products[isotope][self._product_unit]
                    
                    # Filter out zero/negative values for log scale
                    if y_scale == 'log':
                        mask = np.array(y_data) > 0
                        x_plot = np.array(time_data)[mask]
                        y_plot = np.array(y_data)[mask]
                    else:
                        x_plot = time_data
                        y_plot = y_data
                        
                    if len(y_plot) > 0:
                        ax.plot(x_plot, y_plot, marker='o', linewidth=2, markersize=4,
                               color=colors[idx % len(colors)], label=isotope, alpha=0.8)
                        
                        # Mark maximum point with star
                        if show_max:
                            max_idx = np.argmax(y_plot)
                            max_time = x_plot[max_idx]
                            max_value = y_plot[max_idx]
                            ax.plot(max_time, max_value, marker='*', markersize=15,
                                   color='red', markeredgecolor='black', markeredgewidth=1.5,
                                   zorder=5, label=f'Max: {max_value:.2e}')
                            
                            # Add text annotation for max point
                            ax.annotate(f'Peak: {max_value:.2e}\nat {max_time:.1f} {self._time_units}',
                                      xy=(max_time, max_value), xytext=(10, 10),
                                      textcoords='offset points', fontsize=9,
                                      bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                                      arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
                else:
                    # No data for this isotope
                    ax.text(0.5, 0.5, f'{isotope}\nNo data available',
                           ha='center', va='center', transform=ax.transAxes,
                           fontsize=12, color='red')
                
                # Customize subplot
                ax.set_xlabel(f'Time ({self._time_units})', fontsize=11)
                ax.set_ylabel(f'{self._product_unit}', fontsize=11)
                ax.set_title(f'{isotope}', fontsize=12, fontweight='bold')
                ax.set_xscale(x_scale)
                ax.set_yscale(y_scale)
                
                if grid:
                    ax.grid(True, alpha=0.3, linestyle='--')
                
                if show_max and len(y_plot) > 0:
                    ax.legend(loc='best', fontsize=9)
            
            # Hide unused subplots
            for idx in range(num_isotopes, nrows * ncols):
                row = idx // ncols
                col = idx % ncols
                axes[row, col].set_visible(False)
                
            plt.tight_layout()
        
        # Save figure if requested
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
            print(f"Plot saved to: {save_path}")
        
        plt.show()
        
    def summary(self):
        """Print enhanced summary statistics of results"""
        if self.data is None:
            print("No results available. Run scan() first.")
            return
            
        print("\n" + "="*80)
        print("RI PRODUCTION SUMMARY")
        print("="*80)
        print(f"Job Name: {self._job_name}")
        print(f"Time Unit: {self._time_units}")
        print(f"Product Unit: {self._product_unit}")
        print("-"*80)
        
        if self._products:
            summary_table = []
            for isotope in self._products.keys():
                if self._product_unit in self._products[isotope]:
                    values = np.array(self._products[isotope][self._product_unit])
                    max_idx = np.argmax(values)
                    max_value = values[max_idx]
                    max_time = self._time_points[self._time_units][max_idx]
                    final_value = values[-1] if len(values) > 0 else 0
                    
                    # Calculate production rate at peak
                    if max_idx > 0:
                        time_diff = (self._time_points[self._time_units][max_idx] - 
                                   self._time_points[self._time_units][max_idx-1])
                        value_diff = values[max_idx] - values[max_idx-1]
                        rate = value_diff / time_diff if time_diff > 0 else 0
                    else:
                        rate = 0
                        
                    summary_table.append({
                        'Isotope': isotope,
                        f'Peak ({self._product_unit})': f"{max_value:.3e}",
                        f'Peak Time ({self._time_units})': f"{max_time:.1f}",
                        f'Final ({self._product_unit})': f"{final_value:.3e}",
                        f'Peak Rate ({self._product_unit}/{self._time_units})': f"{rate:.3e}"
                    })
                    
            if summary_table:
                summary_df = pd.DataFrame(summary_table)
                print(summary_df.to_string(index=False))
            
        print("="*80)
        
        # Additional statistics
        if self._flux_values and 'values' in self._flux_values:
            flux_values = self._flux_values['values']
            print(f"Neutron Flux Statistics:")
            print(f"  Average: {np.mean(flux_values):.3e} n/cm²·s")
            print(f"  Range: {np.min(flux_values):.3e} - {np.max(flux_values):.3e} n/cm²·s")
            print("="*80)

    def get_summary(self):
        """
        Get summary statistics as a dictionary
        
        Returns
        -------
        summary : dict
            Summary statistics of the results
            - 'job_name': Name of the job
            - 'time_unit': Time unit used
            - 'product_unit': Product unit used
            - 'product_count': Number of products tracked
            - 'neutron_flux_info': Dictionary with flux statistics
            - For each product:
                - '{product}_peak_amount': Peak value
                - '{product}_peak_time': Time at peak
                - '{product}_final_amount': Final value
        """
        if self.data is None:
            return {"error": "No results available. Run scan() first."}
        
        summary = {
            "job_name": self._job_name,
            "time_unit": self._time_units,
            "product_unit": self._product_unit,
            "product_count": 0,
            "neutron_flux_info": {}
        }
        
        # Add neutron flux statistics
        if self._flux_values and 'values' in self._flux_values:
            flux_values = np.array(self._flux_values['values'])
            summary["neutron_flux_info"] = {
                "unit": "n/cm²·s",
                "average": float(np.mean(flux_values)),
                "minimum": float(np.min(flux_values)),
                "maximum": float(np.max(flux_values))
            }
        
        if self._products:
            isotope_count = 0
            
            for isotope in self._products.keys():
                if self._product_unit in self._products[isotope]:
                    isotope_count += 1
                    values = np.array(self._products[isotope][self._product_unit])
                    time_values = np.array(self._time_points[self._time_units])
                    
                    # Basic statistics
                    max_idx = np.argmax(values)
                    max_value = float(values[max_idx])
                    max_time = float(time_values[max_idx])
                    final_value = float(values[-1]) if len(values) > 0 else 0.0

                    # Update summary dictionary
                    summary.update({
                        f"{isotope}_peak_amount": max_value,
                        f"{isotope}_peak_time": max_time,
                        f"{isotope}_final_amount": final_value
                    })
            
            summary["product_count"] = isotope_count

        return summary

class BaseOrigenRI:
    """Base class for ORIGEN RI production scanning"""
    def __init__(self):
        self.target = Target()
        self.product = Product()
        self.reactor = Reactor()
        self.results = Results()
        
        # Default paths and settings
        self._scale_path = r'C:\SCALE-6.3.2'
        self._job_name = f"RI_production_{datetime.now().strftime('%Y%m%d%H%M')}"
        self._working_dir = None

        self._default_flux = 2.2e+14
        
        # Element to atomic number mapping
        self._element_z = {
            'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
            'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
            'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
            'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
            'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
            'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43,
            'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
            'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57,
            'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64,
            'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
            'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78,
            'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85,
            'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92,
            'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99,
            'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103
        }
        
    def set_job_name(self, name: str):
        """Set job name"""
        self._job_name = name
        if self._working_dir is None:
            self._working_dir = Path.cwd() / name
            
    def set_scale_path(self, path: str):
        """Set SCALE installation path"""
        if not os.path.exists(path):
            warnings.warn(f"SCALE path '{path}' does not exist")
        self._scale_path = path
        
    def set_working_dir(self, path: str):
        """Set working directory"""
        self._working_dir = Path(path)
        
    def initialize(self):
        """Initialize all components"""
        self.target = Target()
        self.product = Product()
        self.reactor = Reactor()
        self.results = Results()
        
    def _create_working_dir(self):
        """Create working directory if it doesn't exist"""
        if self._working_dir is None:
            self._working_dir = Path.cwd() / self._job_name
        
        self._working_dir.mkdir(parents=True, exist_ok=True)
        print(f"Working directory: {self._working_dir}")

class InputBuilder:
    """Build ORIGEN input files"""
    def _generate_time_step(self, begin: float, end: float, steps: int, 
                           step_type: str = 'i') -> str:
        """Generate time step string for ORIGEN input
        
        Format: "Ni start_time end_time" for linear
                "Nl start_time end_time" for logarithmic
        where N is the number of intervals (steps-2)
        """
        interval_type = 'i' if step_type == 'lin' else 'l'
        num_intervals = steps - 2 if steps > 4 else 2

        # Calculate intermediate time for better distribution
        if step_type == 'lin':
            first_step = begin + (end - begin) / steps
        else:
            # For log scale, use geometric progression
            if begin <= 0:
                begin = 1e-2  # Small positive value for log scale
            first_step = begin * np.power(end/begin, 1.0/steps)
            
        return f"{num_intervals}{interval_type} {first_step:.6f} {end:.6f}"
    
    def _create_depletion_input(self, config, current_time, cycle_num) -> str:
        """Create ORIGEN depletion cycle input file for flux calculation"""
        # Calculate time boundaries
        cycle_begin = current_time
        cycle_end = current_time + config['cycle_length']
        
        # Generate time step string
        time_step = self._generate_time_step(
            cycle_begin, cycle_end, 
            config['substeps'], config['substeps_type']
        )
        
        # Calculate uranium masses (1 MTHM = 1e6 grams)
        u235_mass = 1e6 * config['enrichment'] / 100
        u238_mass = 1e6 * (1 - config['enrichment'] / 100)
        
        if cycle_num == 1:
            origen_section = f"""
case(cycle{cycle_num}){{
    title="cycle {cycle_num}"
    lib{{
       file="{config['type'].upper()}.f33"
       pos={cycle_num}
    }}
    mat{{
        iso=[92235={u235_mass:.6e} 92238={u238_mass:.6e}]
        units=GRAMS
    }}
    time=[{time_step}]
    power=[{config['substeps']}r{config['power']}]
    save=yes
    gamma{{
        sublib=ALL
        continuum=yes
        immediate=yes
        spont=yes    
        brem_medium=NONE
    }}
    alpha{{ }}
    neutron{{
       alphan_medium=CASE
       alphan_bins=200
    }}
    print{{
        gamma{{
            spectra=yes
            summary=yes
            unbinned_warning=yes
            principal_cutoff=10 % cutoff for principle emitters in percent
        }}
        alpha{{
            summary=yes
            spectra=yes
        }}
        beta{{
            summary=yes
            spectra=yes
        }}
        neutron{{
            summary=yes
            spectra=yes
            detailed=yes
        }}
    }}
}}
"""
        else:       
            origen_section = f"""
case(cycle{cycle_num}){{
    title="cycle {cycle_num}"
    lib{{
       file="{config['type'].upper()}.f33"
       pos={cycle_num}
    }}
    % Use previous material
    time=[{time_step}]
    power=[{config['substeps']}r{config['power']}]
    save=yes
    gamma{{
        sublib=ALL
        continuum=yes
        immediate=yes
        spont=yes    
        brem_medium=NONE
    }}
    alpha{{ }}
    neutron{{
       alphan_medium=CASE
       alphan_bins=200
    }}
    print{{
        gamma{{
            spectra=yes
            summary=yes
            unbinned_warning=yes
            principal_cutoff=10 % cutoff for principle emitters in percent
        }}
        alpha{{
            summary=yes
            spectra=yes
        }}
        beta{{
            summary=yes
            spectra=yes
        }}
        neutron{{
            summary=yes
            spectra=yes
            detailed=yes
        }}
    }}
}}
"""
        return origen_section

    def _create_shutdown_input(self, config, current_time, cycle_num) -> str:
        """Create ORIGEN shutdown input file for flux calculation"""
        interval_begin = current_time
        interval_end = current_time + config['shutdown_time']
        
        time_step = self._generate_time_step(
            interval_begin, interval_end, 
            config['shutdown_time'], 'lin'
        )
        
        origen_section = f"""
case(i{cycle_num}){{
    title="interval {cycle_num}"
    lib{{
       file="end7dec"
       pos=1
    }}
    time=[{time_step}]
    save=yes
    gamma{{
        sublib=ALL
        continuum=yes
        immediate=yes
        spont=yes    
        brem_medium=NONE
    }}
    alpha{{ }}
    neutron{{
       alphan_medium=CASE
       alphan_bins=200
    }}
    print{{
        gamma{{
            spectra=yes
            summary=yes
            unbinned_warning=yes
            principal_cutoff=10 % cutoff for principle emitters in percent
        }}
        alpha{{
            summary=yes
            spectra=yes
        }}
        beta{{
            summary=yes
            spectra=yes
        }}
        neutron{{
            summary=yes
            spectra=yes
            detailed=yes
        }}
    }}
}}
"""
        return origen_section

    def _create_cooling_input(self, config, current_time) -> str:
        """Create ORIGEN cooling input file for flux calculation"""
        cooling_begin = current_time
        cooling_end = current_time + config['cooling_time']
        time_step = self._generate_time_step(
            cooling_begin, cooling_end,
            config['cooling_steps'], config['cooling_steps_type']
        )
        
        origen_section = f"""
case(cool){{
    title="cooling"
    lib{{
       file="end7dec"
       pos=1
    }}
    time=[{time_step}]
    save=yes
    gamma{{
        sublib=ALL
        continuum=yes
        immediate=yes
        spont=yes    
        brem_medium=NONE
    }}
    alpha{{ }}
    neutron{{
       alphan_medium=CASE
       alphan_bins=200
    }}
    print{{
        gamma{{
            spectra=yes
            summary=yes
            unbinned_warning=yes
            principal_cutoff=10 % cutoff for principle emitters in percent
        }}
        alpha{{
            summary=yes
            spectra=yes
        }}
        beta{{
            summary=yes
            spectra=yes
        }}
        neutron{{
            summary=yes
            spectra=yes
            detailed=yes
        }}
    }}
}}
"""
        return origen_section

    def _create_burnup_input(self, config) -> str:
        """Create ORIGEN burnup input file for flux calculation"""
        current_time = 0.0
        origen_section = ""
        for cycle_num in range(config['num_cycles']):
            origen_section += self._create_depletion_input(config, current_time, cycle_num+1)
            if cycle_num >= config['num_cycles'] - 1:
                break
            origen_section += self._create_shutdown_input(config, current_time + config['cycle_length'], cycle_num+1)
            current_time += config['cycle_length'] + config['shutdown_time']
        current_time += config['cycle_length']
        origen_section += self._create_cooling_input(config, current_time)
        return origen_section
        
    def _create_power_input(self) -> str:
        """Create ORIGEN power input file for flux calculation"""
        config = self.reactor.get_config()
        
        # Validate configuration
        if not self.reactor.validate_config():
            raise ValueError("Reactor configuration is incomplete")

        # Build ARP section for cross-section processing
        arp_section = f"""=arp
' library type
{config['library']}
' wt%
{config['enrichment']}
' number of cycles
{config['num_cycles']}
' number of days per cycle
"""
        
        for i in range(config['num_cycles']):
            arp_section += f"{config['cycle_length']} "
            
        arp_section += "\n' cycle-average specific power (MW/MTU)\n"
        for i in range(config['num_cycles']):
            arp_section += f"{config['power']} "
            
        arp_section += "\n' number of interpolated cross section sets generated per cycle\n"
        for i in range(config['num_cycles']):
            arp_section += "1 "
            
        arp_section += f"""\n' moderator density (g/cc)
{config['moderator_density']}
' interpolated output ORIGEN library
{config['type'].upper()}.f33
end

"""
        
        # Build ORIGEN section
        origen_section = """
=origen
solver{
    type=CRAM
    opt{
        order=16
        substeps=4
    }
}

options{
    digits=6
}

bounds{
    neutron=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
    gamma=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
    alpha=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
    beta=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
}

"""
        
        # Track current time for time step calculations
        current_time = 0.0
        
        # Add irradiation cycles
        origen_section += self._create_burnup_input(config)
        
        origen_section += "\nend\n"
        
        return arp_section + origen_section

    def _extract_flux(self, output_file: str) -> List[float]:
        """Extract neutron flux values from ORIGEN output
        
        Returns dictionary with cycle numbers as keys and flux lists as values
        """
        config = self.reactor.get_config()

        if not os.path.exists(output_file):
            raise FileNotFoundError(f"Output file not found: {output_file}")
            
        flux_data = {}
        current_case = None
        
        with open(output_file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            
        # Format: step t0 t1 dt t flux fluence power energy

        lines = content.split('\n')
        i = 0
        check_point = 0

        while i < len(lines):
            line = lines[i]
            
            # Look for case history section
            if 'History overview for case' in line:
                print(f"Found case section: {line.strip()}")
                # Extract case name
                # match = re.search(r"case '(\w+)'", line)
                match = re.search(r"case '([^']+)'", line)
                if match:
                    print(f"Extracting flux for case: {match.group(1)}")
                    current_case = match.group(1)
                    flux_data[current_case] = []
                    
                # Skip to flux data
                i += 1
                while i < len(lines) and 'flux' not in lines[i]:
                    i += 1

                # safe break when no flux data found
                if i >= len(lines):
                    break

                hdr_line_idx = i
                header_tokens = lines[hdr_line_idx].split()
                flux_idx = header_tokens.index("flux")
                
                i += 2  # Skip header and unit lines
                check_point = i # Mark position after header and unit lines
                
                # Read flux values
                while i < len(lines):
                    row = lines[i]
                    s = row.strip()
                    if '=' in row or i > check_point + config['substeps'] or not s:  # End of section
                        break
                    cols = row.split()

                    try:
                        # first col(step) validation: must be integer
                        _ = int(cols[0])
                        # check column count to avoid misreading
                        if len(header_tokens) != len(cols):
                            raise IndexError
                        flux_val = float(cols[flux_idx])
                        flux_data[current_case].append(flux_val)
                    except (ValueError, IndexError):
                        # neglect non-data lines or incomplete rows
                        pass

                    i += 1 # move to next line of table
            else:
                i += 1 # keep searching for case section
                
        # Combine all cycle flux values
        all_flux = []
        cycle_flux_data = {}
        case_counts = 0
        for cycle_num in range(1, self.reactor._num_cycles + 1):
            case_name = f'cycle{cycle_num}'
            if case_name in flux_data:
                all_flux.extend(flux_data[case_name])
                cycle_flux_data[case_name] = flux_data[case_name]
                case_counts += 1
                
        if not all_flux:
            print("Warning: No flux values found in output file")
            print(f"Available cases: {list(flux_data.keys())}")
            # Return default flux values if none found
            return [self._default_flux] * (self.reactor._substeps * self.reactor._num_cycles)
            
        print(f"Extracted {len(all_flux)} flux values from {len(flux_data)} cases")
        return all_flux
    
    def _create_material_input(self) -> str:
        """Create ORIGEN material input file for target irradiation"""
        target_materials = self.target.get_materials()
        target_unit , target_vol = self.target.get_unit_n_vol()

        if target_unit == 'GPERCC' and target_vol is not None:
            # Convert g/cc to grams using volume
            for isotope in target_materials:
                target_materials[isotope] *= target_vol  # grams = g/cc * cc
        
        mat_specs = []
        for isotope, amount in target_materials.items():
            # Parse isotope format (e.g., Mo-98, Tc-99m, I-131)
            parts = isotope.replace('-', ' ').split()
            if len(parts) >= 2:
                element = parts[0]
                mass_str = parts[1].rstrip('m')  # Remove 'm' if metastable
                
                # Get atomic number
                z_num = str(self._element_z.get(element.capitalize()))
                if z_num:
                    # Handle metastable states
                    if 'm' in parts[1]:
                        # ORIGEN uses 1 suffix for metastable (e.g., 1043099 for Tc-99m)
                        mat_specs.append(f"1{z_num.zfill(3)}{mass_str.zfill(3)}={amount:.6e}")
                    else:
                        mat_specs.append(f"{z_num}{mass_str.zfill(3)}={amount:.6e}")
                else:
                    print(f"Warning: Unknown element '{element}', skipping")
            elif len(parts) == 1 and parts[0].isalpha():
                # Element only, use natural abundance
                element = parts[0]
                z_num = self._element_z.get(element.capitalize())
                if z_num:
                    mat_specs.append(f"{z_num}000={amount:.6e}")
                else:
                    print(f"Warning: Unknown element '{element}', skipping")
            elif len(parts) == 1:
                token = parts[0]
                m = re.fullmatch(r'([A-Za-z]{1,3})(\d{1,3})(m\d?)?$', token, flags=re.I)
                if m:
                    element = m.group(1).capitalize()
                    mass_str = m.group(2)              # 예: "99"
                    meta = m.group(3)                  # 예: "m" 또는 "m2" 또는 None
                    z_num = str(self._element_z.get(element.capitalize()))
                    if z_num:
                        if meta:
                            mat_specs.append(f"1{z_num.zfill(3)}{mass_str.zfill(3)}={amount:.6e}")
                        else:
                            mat_specs.append(f"{z_num}{mass_str.zfill(3)}={amount:.6e}")
                    else:
                        print(f"Warning: Unknown element '{element}', skipping")
                else:
                    print(f"Warning: Unrecognized material format '{isotope}', skipping")
            else:
                print(f"Warning: Unrecognized material format '{isotope}', skipping")


        if not mat_specs:
            raise ValueError("No valid target materials after parsing")
            
        mat_string = ' '.join(mat_specs)

        return mat_string

    def _create_flux_depletion_input(self, config, current_time, cycle_num, flux_values, mat_string, target_unit, fixed_neutron_flux, fixed_neutron_flux_value) -> str:
        """Create ORIGEN depletion cycle input file for flux calculation"""
        # Calculate time boundaries
        cycle_begin = current_time
        cycle_end = current_time + config['cycle_length']
        
        # Generate time step string
        time_step = self._generate_time_step(
            cycle_begin, cycle_end, 
            config['substeps'], config['substeps_type']
        )

        # flux string
        if not fixed_neutron_flux:
            flux_string = ' '.join([f"{f:.6e}" for f in flux_values])
        else:
            flux_values = np.ones(len(flux_values)) * fixed_neutron_flux_value
            flux_string = ' '.join([f"{f:.6e}" for f in flux_values.tolist()])
        flux_string = "\n          ".join(
        " ".join(f"{x:.6e}" for x in flux_values[i:i+5])
        for i in range(0, len(flux_values), 5)
        )

        target_unit = "GRAMS" if target_unit == 'GPERCC' else target_unit
        
        if cycle_num == 1:
            origen_section = f"""
case(cycle{cycle_num}){{
    title="cycle {cycle_num}"
    lib{{
       file="{config['type'].upper()}.f33"
       pos={cycle_num if not fixed_neutron_flux else 1}
    }}
    mat{{
        iso=[{mat_string}]
        units={target_unit}
    }}
    time=[{time_step}]
    flux=[{flux_string}]
    save=yes
    gamma{{
        sublib=ALL
        continuum=yes
        immediate=yes
        spont=yes    
        brem_medium=NONE
    }}
    alpha{{ }}
    neutron{{
       alphan_medium=CASE
       alphan_bins=200
    }}
    print{{
        gamma{{
            spectra=yes
            summary=yes
            unbinned_warning=yes
            principal_cutoff=10 % cutoff for principle emitters in percent
        }}
        alpha{{
            summary=yes
            spectra=yes
        }}
        beta{{
            summary=yes
            spectra=yes
        }}
        neutron{{
            summary=yes
            spectra=yes
            detailed=yes
        }}
    }}
}}

"""
        else:       
            origen_section = f"""
case(cycle{cycle_num}){{
    title="cycle {cycle_num}"
    lib{{
       file="{config['type'].upper()}.f33"
       pos={cycle_num if not fixed_neutron_flux else 1}
    }}
    % Use previous material
    time=[{time_step}]
    flux=[{flux_string}]
    save=yes
    gamma{{
        sublib=ALL
        continuum=yes
        immediate=yes
        spont=yes    
        brem_medium=NONE
    }}
    alpha{{ }}
    neutron{{
       alphan_medium=CASE
       alphan_bins=200
    }}
    print{{
        gamma{{
            spectra=yes
            summary=yes
            unbinned_warning=yes
            principal_cutoff=10 % cutoff for principle emitters in percent
        }}
        alpha{{
            summary=yes
            spectra=yes
        }}
        beta{{
            summary=yes
            spectra=yes
        }}
        neutron{{
            summary=yes
            spectra=yes
            detailed=yes
        }}
    }}
}}

"""
        return origen_section

    def _create_flux_irradiation_input(self, config, flux_value, mat_string, target_unit, fixed_neutron_flux) -> str:
        """Create ORIGEN burnup input file for flux calculation"""
        current_time = 0.0
        origen_section = ""
        fixed_neutron_flux_value = flux_value[0]
        flux_split = [a.tolist() for a in np.array_split(np.asarray(flux_value, float), config['num_cycles'])]
        for cycle_num in range(config['num_cycles']):
            origen_section += self._create_flux_depletion_input(config, current_time, cycle_num+1, flux_split[cycle_num], mat_string, target_unit, fixed_neutron_flux, fixed_neutron_flux_value)
            if cycle_num >= config['num_cycles'] - 1:
                break
            origen_section += self._create_shutdown_input(config, current_time + config['cycle_length'], cycle_num+1)
            current_time += config['cycle_length'] + config['shutdown_time']
        current_time += config['cycle_length']
        origen_section += self._create_cooling_input(config, current_time)
        return origen_section

    def _create_activation_input(self, flux_values: List[float], fixed_neutron_flux: bool) -> str:
        """Create ORIGEN activation input file for target irradiation"""
        config = self.reactor.get_config()
        target_materials = self.target.get_materials()
        target_unit , target_vol = self.target.get_unit_n_vol()
        
        if not target_materials:
            raise ValueError("No target materials specified")
        
        # Build shell section to copy CXN library
        shell_section = f"""=shell
cp ${{INPDIR}}/{config['type'].upper()}.f33 {config['type'].upper()}.f33
end

"""
        
        # Build ORIGEN section
        origen_section = """=origen
solver{
    type=CRAM
    opt{
        order=16
        substeps=4
    }
}

options{
    digits=6
}

bounds{
    neutron=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
    gamma=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
    alpha=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
    beta=[ 10e8
            7i 9e8 1e8
            7i 9e7 1e7
            7i 9e6 1e6
            7i 9e5 1e5
            7i 9e4 1e4
            7i 9e3 1e3
            7i 9e2 1e2
            7i 9e1 1e1
            7i 9e0 1e0
            7i 9e-1 1e-1
            7i 9e-2 1e-2
            7i 9e-3 1e-3
            7i 9e-4 1e-4
            7i 9e-5 1e-5
            7i 9e-6 1e-6
            7i 9e-7 1e-7
            7i 9e-8 1e-8 ] % group boundaries (eV) in descending order
}

"""
        
        # Build material specification string
        mat_string = self._create_material_input()
        
        origen_section += self._create_flux_irradiation_input(config, flux_values, mat_string, target_unit, fixed_neutron_flux)
        
        origen_section += "\nend\n"
        
        return shell_section + origen_section

class Runner:
    """Base class for running external executables"""
    def _run_scale(self, input_file: str, timeout: int = 3600) -> bool:
        """Run SCALE with input file
        
        Parameters
        ----------
        input_file : str
            Input filename
        timeout : int
            Maximum runtime in seconds
        """
        scale_exe = Path(self._scale_path) / 'bin' / 'scalerte.exe'

                # Try alternative paths if not found
        if not scale_exe.exists():
            print(f"Warning: SCALE executable not found at {scale_exe}, trying alternative version")
            scale_exe = Path(self._scale_path.replace('6.3.2', '6.3.1')) / 'bin' / 'scalerte.exe'
            try:
                scale_exe.exists()
                print(f"Found alternative path: {scale_exe}")
            except Exception as e:
                raise FileNotFoundError(f"SCALE executable not found: {scale_exe}")
            
        print(f"Running SCALE with {input_file}...")
        
        try:

            # Prepare command
            cmd = [str(scale_exe), '-m', '-p', input_file]
            
            # Run SCALE
            result = subprocess.run(
                cmd,
                cwd=self._working_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
                creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == 'nt' else 0
            )
            
            # Check for errors
            if result.returncode != 0:
                print(f"SCALE returned error code: {result.returncode}")
                if result.stderr:
                    print(f"Error output: {result.stderr[:500]}")
                return False
                
            print(f"SCALE completed successfully")
            return True
            
        except subprocess.TimeoutExpired:
            print(f"SCALE timed out after {timeout} seconds")
            return False
        except Exception as e:
            print(f"Error running SCALE: {e}")
            return False
    
    def _run_obiwan(self, f71_file: str, output_format: str = 'csv') -> Dict[str, str]:
        """Run OBIWAN to extract results from F71 files
        
        Parameters
        ----------
        f71_files : List[str]
            List of F71 binary files to process
        output_format : str
            Output format ('csv', 'ii.json') *currently only 'csv' is supported*
            
        Returns
        -------
        Dict[str, str]
            Mapping of F71 files to output files
        """
        obiwan_exe = Path(self._scale_path) / 'bin' / 'obiwan.exe'
        
        # Try alternative paths if not found
        if not obiwan_exe.exists():
            print(f"Warning: SCALE executable not found at {obiwan_exe}, trying alternative version")
            obiwan_exe = Path(self._scale_path.replace('6.3.2', '6.3.1')) / 'bin' / 'obiwan.exe'
            try:
                obiwan_exe.exists()
                print(f"Found alternative path: {obiwan_exe}")
            except Exception as e:
                raise FileNotFoundError(f"OBIWAN executable not found")
            
        output_files = {}
        
        f71_path = self._working_dir / f71_file
        if not f71_path.exists():
            raise FileNotFoundError(f"Warning: F71 file not found: {f71_file}")
        
        print(f"Processing {f71_file} with OBIWAN...")
        
        for unit in ['gram', 'curi', 'becq', 'atom']:
            output_file = f71_file.replace('.f71', f'_{unit}.{output_format}')
            output_path = self._working_dir / output_file

            cmd = [
                str(obiwan_exe),
                'view',
                f'-format={output_format}',
                f'-units={unit}',     # <- 'atom'
                '-symbols=0',
                str(f71_path.name)    # cwd를 working_dir로 주므로 파일명만
            ]
            print("  Running OBIWAN:", ' '.join(cmd))

            try:
                # 셸 리다이렉션 대신 stdout을 파일로 직접 연결
                with open(output_path, 'w', encoding='utf-8', newline='') as out:
                    result = subprocess.run(
                        cmd,
                        cwd=self._working_dir,
                        stdout=out,
                        stderr=subprocess.PIPE,
                        text=True,
                        check=False,
                        creationflags=(getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if os.name == 'nt' else 0),
                    )
                if result.returncode != 0:
                    # 에러 메시지 보여주기
                    err = result.stderr.strip()
                    print(f"  Error processing unit={unit} (rc={result.returncode})")
                    if err:
                        print(f"  stderr: {err[:1000]}")
                    # 실패 시 생성된 빈 파일 삭제(있으면)
                    try:
                        if output_path.exists() and output_path.stat().st_size == 0:
                            output_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                else:
                    output_files[unit] = output_file
                    print(f"  Created: {output_file}")
            except Exception as e:
                print(f"  Exception running OBIWAN for unit={unit}: {e}")
        return output_files

    def _parse_obiwan_output(self, output_files: Dict[str, str], result_name: str, flux_values: List[float]) -> dict:
        """Parse OBIWAN output files to extract isotope activities
        
        Parameters
        ----------
        output_files : Dict[str, str]
        result_name : str
        flux_values : List[float]

        Returns
        -------
        json-like dict
        """
        products = self.product.get_product_as_idform()
        
        # Initialize results storage
        results = {}
                        
        # Parse each output file
        for unit, csv_file in output_files.items():
            csv_path = self._working_dir / csv_file
            
            if not csv_path.exists():
                raise ValueError(f"Warning: CSV file not found: {csv_file}")
                
            try:
                # Read OBIWAN CSV output with proper dtype handling
                # OBIWAN CSV format has specific structure we need to parse
                # Skip first line if needed
                df = pd.read_csv(csv_path, skiprows=1, index_col=0, dtype=str, low_memory=False)
                df.index = df.index.str.strip() # strip index names

                # Convert numeric columns to float (except index)
                for col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

                # Parse the CSV data
                # This includes headers and isotope concentrations at each time step.
                # Parse isotope concentrations
                # This would need proper CSV parsing based on OBIWAN format.
                """
                Example OBIWAN CSV format:
                        case	1	1	1	1	1	1
                        step	0	1	2	3	4	5
                        time	0.00E+00	8.64E+05	1.73E+06	2.59E+06	3.46E+06	4.32E+06
                        power	3.25E-06	3.25E-06	3.26E-06	3.26E-06	3.27E-06	3.27E-06
                        flux	2.86E+14	2.86E+14	2.85E+14	2.85E+14	2.85E+14	2.85E+14
                        volume	1.00E+00	1.00E+00	1.00E+00	1.00E+00	1.00E+00	1.00E+00
                10001001	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00
                10001002	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00
                10001003	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00
                10002003	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00
                10002004	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00
                10002005	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00	0.00E+00
                """

                time = df.loc["time"].astype(float) # Note: time in second
                # Create DataFrame
                result = pd.DataFrame({"time": time.values})
                
                if not products:
                    raise ValueError("Warning: No products specified, extracting all isotopes")
                else:
                    for isotope , id_form in products.items():
                        # Find product in CSV and extract values
                        # Sum all sublibs (1: LT,2: FP,3: AC) values
                        """
                        idform='{:S}{:I}{:ZZZ}{:AAA}'
                        {:S} - sublib integer
                        {:I} - isomeric state integer
                        {:ZZZ} - up to 3 digits of atomic number (also Z, ZZ)
                        {:AAA} - up to 3 digits of mass number (also A, AA)

                        classification of sublib integer is note neede in this case. 
                        """
                        prefixes = ["1", "2", "3"]
                        iso_nums = [s + id_form for s in prefixes]
                        iso_existing = [iso for iso in iso_nums if iso in df.index]
                        if iso_existing:
                            iso_sum = df.loc[iso_existing].astype(float).sum(axis=0)
                            result[isotope] = iso_sum.values
                        else:
                            print(f"Warning: Isotope {isotope} ({id_form}) not found in {csv_file}")
                            result[isotope] = 0.0
            except Exception as e:
                print(f"Error parsing {csv_file}: {e}")
            results[unit] = result

        """
        Change format of results from Dict[str, pd.DataFrame] to json-like dict
        {
            "job_name": str,

            "reactor_config": dict,
            
            "target_info": {
                "materials": dict,
                "unit": str,
                "volume_cc": float
            },

            "time": {
                "unit": "second", "minute", "hour", "day", "year"
                "second": list
                "hour": list
                "day": list
                "year": list
            },

            neutron_flux: {
                "unit": "n/cm2/s",
                "n/cm2/s": list,
            },

            "isotopes": {
                "units": "gram", "curi", "becq", "mol"

                "isotope1": {
                    "unit1": list
                    "unit2": list
                    ...
                }

                "isotope2": {
                    "unit1": list
                    "unit2": list
                    ...
                }
                ...
            }

        }

        """
        # The input `output_files` is a dictionary: {unit: pd.DataFrame}

        # Get target information
        target_materials = self.target.get_materials()
        target_unit, target_vol = self.target.get_unit_n_vol()
        target_info = {
            "materials": target_materials,
            "unit": target_unit,
            "volume_cc": target_vol
        }

        # The DataFrame has 'time' and isotope columns.
        # Use the first available DataFrame to get the time array.
        time_df = next(iter(results.values()), None)
        if time_df is None or "time" not in time_df.columns:
            print("  Warning: No time data found in OBIWAN output.")
            return {}

        time_sec = time_df["time"].values
        num_points = len(time_sec)

        # Prepare time arrays in various units
        time_data = {
            "second": time_sec.tolist(),
            "minute": (time_sec / 60).tolist(),
            "hour": (time_sec / 3600).tolist(),
            "day": (time_sec / 86400).tolist(),
            "month": (time_sec / (86400 * 30.44)).tolist(),
            "year": (time_sec / (86400 * 365.25)).tolist()
        }

        # Neutron flux is obtained from the previous steps.
        neutron_flux_data = {
            "unit": "n/cm2/s",
            "values": flux_values
        }

        # Structure isotope data
        isotopes_data = {}
        tracked_products = list(products.keys())
        for isotope in tracked_products:
            isotopes_data[isotope] = {}
            for unit, df in results.items():
                density_unit = f"{unit}percc"
                if isotope in df.columns:
                    isotopes_data[isotope][unit] = df[isotope].tolist()
                    isotopes_data[isotope][density_unit] = (df[isotope]/target_vol).tolist() if target_vol else [0.0] * num_points
                    if unit == 'atom':
                        # Convert atom to mol
                        isotopes_data[isotope]['mol'] = (df[isotope] / scipy.constants.N_A).tolist()
                        isotopes_data[isotope]['molpercc'] = (df[isotope] / scipy.constants.N_A / target_vol).tolist() if target_vol else [0.0] * num_points
                else:
                    # If an isotope is missing for a unit, fill with zeros.
                    isotopes_data[isotope][unit] = [0.0] * num_points
                    isotopes_data[isotope][density_unit] = [0.0] * num_points
                    if unit == 'atom':
                        # Convert atom to mol
                        isotopes_data[isotope]['mol'] = [0.0] * num_points
                        isotopes_data[isotope]['molpercc'] = [0.0] * num_points
                    print(f"  Warning: Isotope {isotope} missing in unit {unit}, filling with zeros.")
        
        # Assemble the final JSON-like dictionary
        final_results = {
            "job_name": result_name,
            "reactor_config": self.reactor.get_config(),
            "target_info": target_info,
            "time": time_data,
            "neutron_flux": neutron_flux_data,
            "products": isotopes_data
        }

        # Export the dictionary to a JSON file
        json_path = self._working_dir / f"{result_name}_results.json"
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(final_results, f, indent=4)
                print(f"  Results successfully exported to JSON: {json_path}")
        except TypeError as e:
            print(f"  Error: Failed to serialize results to JSON. {e}")
        except IOError as e:
            print(f"  Error: Failed to write JSON file. {e}")

        return final_results

class OrigenRI(BaseOrigenRI, InputBuilder, Runner):
    """Main class for RI production scanning using ORIGEN"""        

    _banner = """

  ██████╗ ██████╗  ██╗  ██████╗ ███████╗███╗   ██╗   ██████╗  ██╗
 ██╔═══██╗██╔══██╗ ██║ ██╔════╝ ██╔════╝████╗  ██║   ██╔══██╗ ██║
 ██║   ██║██████╔╝ ██║ ██║  ███╗█████╗  ██╔██╗ ██║   ██████╔╝ ██║
 ██║   ██║██╔══██╗ ██║ ██║   ██║██╔══╝  ██║╚██╗██║   ██╔══██╗ ██║
 ╚██████╔╝██║  ██║ ██║ ╚██████╔╝███████╗██║ ╚████║   ██║  ██║ ██║
  ╚═════╝ ╚═╝  ╚═╝ ╚═╝  ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝  ╚═╝ ╚═╝   ver. 0.1

              Simulation Framework for Radioisotope Production Approximation
              Engined by SCALE 6.3.x
                 """

    def __init__(self):
        super().__init__()
        self._fixed_neutron_flux = False  # Whether to use fixed neutron flux for activation steps
        print(self.__repr__())

    @classmethod
    def __repr__(cls):
        return cls._banner

    def set_fixed_neutron_flux(self, fixed: bool):
        """Set whether to use fixed neutron flux for activation steps"""
        self._fixed_neutron_flux = fixed

    def scan(self):
        """Execute the complete RI production scan workflow"""
        print("\n" + "="*60)
        print(f"RI PRODUCTION FAST SCAN")
        print(f"Job: {self._job_name}")
        print("="*60)
        
        # Validate inputs
        if not self.reactor.validate_config():
            raise ValueError("Reactor configuration is incomplete")
        if not self.target.get_materials():
            raise ValueError("No target materials specified")
            
        # Create working directory
        self._create_working_dir()
        original_dir = os.getcwd()
        os.chdir(self._working_dir)
        
        try:
            # Step 1: Power calculation for neutron flux
            print("\n[Step 1/7] Creating power calculation input...")
            power_input = self._create_power_input()
            power_file = 'origen_power.inp'
            
            with open(power_file, 'w') as f:
                f.write(power_input)
            print(f"  Created: {power_file}")
                
            # Step 2: Run ORIGEN for power calculation
            print("\n[Step 2/7] Running ORIGEN power calculation...")
            if not self._run_scale(power_file):
                raise RuntimeError("Power calculation failed")
                
            # Step 3: Extract flux values
            print("\n[Step 3/7] Extracting neutron flux values...")
            output_file = power_file.replace('.inp', '.out')
            flux_values = self._extract_flux(output_file)
            
            if not flux_values:
                raise ValueError("Error: No flux values found")
            else:
                print(f"  Flux range: {min(flux_values):.2e} - {max(flux_values):.2e} n/cm²·s")
                
            # Step 4: Create activation input
            """
            Give user an option to use fixed neutron flux for step 4 and 5 (activation) as user provided.
            This means use pwr.f71 pos=1 and initial flux value for step 4 and 5.
            This is useful when user wants to simulate a specific flux condition.
            """
            print("\n[Step 4/7] Creating activation calculation input...")
            activation_input = self._create_activation_input(flux_values, self._fixed_neutron_flux)
            activation_file = 'origen_ri.inp'
            print(f"  Using {'fixed' if self._fixed_neutron_flux else 'variable'} neutron flux for activation steps")
            
            with open(activation_file, 'w') as f:
                f.write(activation_input)
            print(f"  Created: {activation_file}")
                
            # Step 5: Run ORIGEN for activation
            print("\n[Step 5/7] Running ORIGEN activation calculation...")
            if not self._run_scale(activation_file):
                raise RuntimeError("Activation calculation failed")
                
            # Step 6: Extract results with OBIWAN
            print("\n[Step 6/7] Extracting results with OBIWAN...")
            
            # Find activation F71 files
            f71_file = activation_file.replace('.inp', '.f71')
                
            output_files = self._run_obiwan(f71_file, 'csv')
                
            # Step 7: Parse and store results
            print("\n[Step 7/7] Parsing results...")
            
            result_name = self._job_name
            try:
                results_df = self._parse_obiwan_output(output_files, result_name, flux_values)
                self.results.store(results_df)
            except Exception as e:
                raise ValueError(f"  Error parsing OBIWAN output: {e}")
            if not results_df:
                raise ValueError("  Error: No results extracted")
                
            print("\n" + "="*60)
            print("SCAN COMPLETED SUCCESSFULLY")
            print("="*60)
            
            # Print summary
            # self.results.summary()
            
        except Exception as e:
            print(f"\nError during scan: {e}")
            raise
            
        finally:
            # Return to original directory
            os.chdir(original_dir)


# Module-level convenience functions
def create_pwr_case(job_name: str = None) -> OrigenRI:
    """Create a pre-configured PWR case"""
    case = OrigenRI()
    if job_name:
        case.set_job_name(job_name)
    case.reactor.set_type('PWR')
    case.set_fixed_neutron_flux(True)  # Use fixed neutron flux for activation steps
    return case


def create_candu_case(job_name: str = None) -> OrigenRI:
    """Create a pre-configured CANDU case"""
    case = OrigenRI()
    if job_name:
        case.set_job_name(job_name)
    case.reactor.set_type('CANDU')
    case.set_fixed_neutron_flux(True)  # Use fixed neutron flux for activation steps
    return case


# # Example usage
# if __name__ == "__main__":
#     print("OrigenRI Module - Example Usage")
#     print("-" * 40)
    
#     # Create a PWR case
#     ri_case = create_pwr_case("example_pwr_mo99")
    
#     # Add target materials
#     ri_case.target.unit('GRAMS')
#     ri_case.target.add('Mo-98', 10.0)  # 10 grams of Mo-98
    
#     # Add products to track
#     ri_case.product.add('Mo-99')
#     ri_case.product.add('Tc-99')
#     ri_case.product.add('Tc-99m')
    
#     # Customize reactor parameters if needed
#     # ri_case.reactor.set_power(45.0)  # Increase power
#     # ri_case.reactor.set_enrichment(4.5)  # Adjust enrichment
#     ri_case.reactor.set_substeps('log',100)
    
#     # Run the scan
#     ri_case.scan()
    
#     print("\nExample setup complete")

class MTOrigenRI(BaseOrigenRI, InputBuilder, Runner):
    """Multi-target RI production scanning using ORIGEN"""

    _banner = """

  ██████╗ ██████╗  ██╗  ██████╗ ███████╗███╗   ██╗   ██████╗  ██║
 ██╔═══██╗██╔══██╗ ██║ ██╔════╝ ██╔════╝████╗  ██║   ██╔══██╗ ██║ 
 ██║   ██║██████╔╝ ██║ ██║  ███╗█████╗  ██╔██╗ ██║   ██████╔╝ ██║
 ██║   ██║██╔══██╗ ██║ ██║   ██║██╔══╝  ██║╚██╗██║   ██╔══██╗ ██║
 ╚██████╔╝██║  ██║ ██║ ╚██████╔╝███████╗██║ ╚████║   ██║  ██║ ██║
  ╚═════╝ ╚═╝  ╚═╝ ╚═╝  ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝  ╚═╝ ╚═╝   Multi-Target ver. 0.1

              Simulation Framework for Radioisotope Production Approximation
              Engined by SCALE 6.3.x
                 """

    def __init__(self):
        super().__init__()
        self._targets = {}  # Dictionary to store multiple targets {case_name: Target}
        self._case_names = []
        self._results = {}  # Store results for each case
        self._summaries = {}  # Store summaries for each case
        self._fixed_neutron_flux = False
        print(self.__repr__())
        
    @classmethod
    def __repr__(cls):
        return cls._banner
        
    def add_target_case(self, case_name: str, target: Target):
        """Add a target case for multi-target analysis
        
        Parameters
        ----------
        case_name : str
            Name of the target case
        target : Target
            Target configuration
        """
        if case_name in self._targets:
            print(f"Warning: Case '{case_name}' already exists, overwriting")
        
        self._targets[case_name] = target
        if case_name not in self._case_names:
            self._case_names.append(case_name)
        print(f"Added target case: {case_name}")
        
    def remove_target_case(self, case_name: str):
        """Remove a target case"""
        if case_name in self._targets:
            del self._targets[case_name]
            if case_name in self._case_names:
                self._case_names.remove(case_name)
            print(f"Removed target case: {case_name}")
        else:
            print(f"Case '{case_name}' not found")
            
    def list_target_cases(self):
        """List all target cases"""
        if not self._targets:
            print("No target cases defined")
            return
            
        print("\nTarget Cases:")
        print("-" * 50)
        for i, case_name in enumerate(self._case_names, 1):
            target = self._targets[case_name]
            materials = target.get_materials()
            unit, volume = target.get_unit_n_vol()
            print(f"{i}. {case_name}")
            print(f"   Materials: {materials}")
            print(f"   Unit: {unit}, Volume: {volume} cc")
            
    def set_fixed_neutron_flux(self, fixed: bool):
        """Set whether to use fixed neutron flux for activation steps"""
        self._fixed_neutron_flux = fixed
        
    def _create_case_directory(self, case_name: str) -> Path:
        """Create directory for specific case"""
        case_dir = self._working_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        return case_dir
        
    def _copy_required_files(self, case_dir: Path):
        """Copy required files for activation calculation to case directory"""
        config = self.reactor.get_config()
        reactor_type = config['type'].upper()
        
        # Source files from main working directory
        f33_source = self._working_dir / f"{reactor_type}.f33"
        
        # Destination files in case directory
        f33_dest = case_dir / f"{reactor_type}.f33"
        
        try:
            if f33_source.exists():
                shutil.copy2(f33_source, f33_dest)
                print(f"    Copied {f33_source.name} to {case_dir.name}/")
            else:
                raise FileNotFoundError(f"Required file not found: {f33_source}")
                
        except Exception as e:
            raise RuntimeError(f"Failed to copy required files to {case_dir}: {e}")
            
    def _run_case_activation(self, case_name: str, flux_values: List[float]) -> dict:
        """Run activation calculation for a specific case"""
        print(f"\n  [Case: {case_name}] Creating activation input...")
        
        # Create case directory
        case_dir = self._create_case_directory(case_name)
        
        # Copy required files (only f33, not f71)
        self._copy_required_files(case_dir)
        
        # Store original states
        original_target = self.target
        original_working_dir = self._working_dir
        original_cwd = os.getcwd()
        
        try:
            # Switch to case-specific states
            self.target = self._targets[case_name]
            self._working_dir = case_dir  # Update working directory for _run_scale
            os.chdir(case_dir)
            
            # Create activation input for this case
            activation_input = self._create_activation_input(flux_values, self._fixed_neutron_flux)
            activation_file = f'origen_ri_{case_name}.inp'
            
            with open(activation_file, 'w') as f:
                f.write(activation_input)
            print(f"    Created: {activation_file}")
            
            # Run ORIGEN for activation (uses self._working_dir which is now case_dir)
            print(f"  [Case: {case_name}] Running ORIGEN activation...")
            if not self._run_scale(activation_file):
                raise RuntimeError(f"Activation calculation failed for case: {case_name}")
                
            # Extract results with OBIWAN (uses self._working_dir which is now case_dir)
            print(f"  [Case: {case_name}] Extracting results with OBIWAN...")
            f71_file = activation_file.replace('.inp', '.f71')
            output_files = self._run_obiwan(f71_file, 'csv')
            
            # Parse results (uses self._working_dir which is now case_dir)
            print(f"  [Case: {case_name}] Parsing results...")
            result_name = f"{self._job_name}_{case_name}"
            results_df = self._parse_obiwan_output(output_files, result_name, flux_values)
            
            if not results_df:
                raise ValueError(f"No results extracted for case: {case_name}")
                
            return results_df
            
        finally:
            # Restore original states
            self.target = original_target
            self._working_dir = original_working_dir
            os.chdir(original_cwd)
            
    def scan_multiple_targets(self):
        """Execute multi-target RI production scan workflow"""
        if not self._targets:
            raise ValueError("No target cases defined. Use add_target_case() first.")
            
        print("\n" + "="*70)
        print(f"MULTI-TARGET RI PRODUCTION SCAN")
        print(f"Job: {self._job_name}")
        print(f"Target Cases: {len(self._targets)}")
        print("="*70)
        
        # Validate inputs
        if not self.reactor.validate_config():
            raise ValueError("Reactor configuration is incomplete")
        if not self.product.get_products():
            raise ValueError("No products specified")
            
        # Create working directory
        self._create_working_dir()
        original_dir = os.getcwd()
        os.chdir(self._working_dir)
        
        try:
            # Steps 1-3: Common flux calculation (same for all targets)
            print("\n[Step 1/3] Creating power calculation input...")
            power_input = self._create_power_input()
            power_file = 'origen_power.inp'
            
            with open(power_file, 'w') as f:
                f.write(power_input)
            print(f"  Created: {power_file}")
                
            print("\n[Step 2/3] Running ORIGEN power calculation...")
            if not self._run_scale(power_file):
                raise RuntimeError("Power calculation failed")
                
            print("\n[Step 3/3] Extracting neutron flux values...")
            output_file = power_file.replace('.inp', '.out')
            flux_values = self._extract_flux(output_file)
            
            if not flux_values:
                raise ValueError("No flux values found")
            else:
                print(f"  Flux range: {min(flux_values):.2e} - {max(flux_values):.2e} n/cm²·s")
                
            # Steps 4-7: Run for each target case
            print(f"\n[Steps 4-7] Processing {len(self._targets)} target cases...")
            
            for i, case_name in enumerate(self._case_names, 1):
                print(f"\n--- Processing Case {i}/{len(self._targets)}: {case_name} ---")
                
                try:
                    # Run activation for this case
                    results_df = self._run_case_activation(case_name, flux_values)
                    
                    # Store raw results only
                    self._results[case_name] = results_df
                    # Summary is generated afterwards.
                    
                    print(f"  [Case: {case_name}] Completed successfully")
                    
                except Exception as e:
                    print(f"  [Case: {case_name}] Failed: {e}")
                    # Continue with other cases
                    continue
                    
            # Export combined results
            self._export_combined_results()

            print("\n" + "="*70)
            print("MULTI-TARGET SCAN COMPLETED")
            print(f"Successful cases: {len(self._results)}/{len(self._targets)}")
            print("="*70)
            
            # Print comparison summary
            self.print_comparison_summary()
            
        except Exception as e:
            print(f"\nError during multi-target scan: {e}")
            raise
            
        finally:
            os.chdir(original_dir)
            
    def _export_combined_results(self):
        """Export all results to a single JSON file"""
        if not self._results:
            print("No results to export")
            return
            
        combined_results = {
            "job_name": self._job_name,
            "scan_timestamp": datetime.now().isoformat(),
            "reactor_config": self.reactor.get_config(),
            "product_list": self.product.get_products(),
            "number_of_cases": len(self._results),
            "cases": self._results
        }
        
        json_path = self._working_dir / f"{self._job_name}_all_results.json"
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(combined_results, f, indent=2)
            print(f"\nCombined results exported to: {json_path}")
        except Exception as e:
            print(f"Error exporting combined results: {e}")

    def get_comparison_dataframe(self, time_unit='day', product_unit='curi') -> pd.DataFrame:
        """Generate comparison DataFrame from all case results with specified units
        
        Parameters
        ----------
        time_unit : str
            Time unit ('second', 'minute', 'hour', 'day', 'month', 'year')
        product_unit : str
            Product unit ('gram', 'mole', 'becq', 'curi', 'atom', etc.)
            
        Returns
        -------
        pd.DataFrame
            Comparison table with columns: 'case_name', 'job_name', 'time_unit', 
            'product_unit', 'product_count', '{product}_peak_amount', 
            '{product}_peak_time', '{product}_final_amount'
        """


        if not self._results:
            raise ValueError("No results available. Run scan_multiple_targets() first.")
        
        # Clear previous summaries and process with new units
        self._summaries = {}

        # Process each case with specified units
        for case_name, case_df in self._results.items():
            try:
                processed_results = Results()
                processed_results.set_units(product_unit)
                processed_results.set_times(time_unit)
                processed_results.store(case_df)
                self._summaries[case_name] = processed_results.get_summary()
            except Exception as e:
                print(f"Warning: Failed to process case '{case_name}' with units {product_unit}/{time_unit}: {e}")
                continue

        # Collect all products across all cases
        all_products = set()
        for summary in self._summaries.values():
            if "error" in summary:
                continue
            for key in summary.keys():
                if key.endswith('_peak_amount'):
                    product = key.replace('_peak_amount', '')
                    all_products.add(product)
                    
        all_products = sorted(list(all_products))
        
        # Build comparison data
        comparison_data = []
        
        for case_name, summary in self._summaries.items():
            if "error" in summary:
                print(f"Warning: Skipping case '{case_name}' due to error: {summary.get('error', 'Unknown error')}")
                continue
                
            row = {
                'case_name': case_name,
                'job_name': summary.get('job_name', ''),
                'time_unit': summary.get('time_unit', ''),
                'product_unit': summary.get('product_unit', ''),
                'product_count': summary.get('product_count', 0)
            }
            
            # Add product-specific data
            for product in all_products:
                row[f'{product}_peak_amount'] = summary.get(f'{product}_peak_amount', 0.0)
                row[f'{product}_peak_time'] = summary.get(f'{product}_peak_time', 0.0)
                row[f'{product}_final_amount'] = summary.get(f'{product}_final_amount', 0.0)
                
            comparison_data.append(row)
            
        return pd.DataFrame(comparison_data)
        
    def print_comparison_summary(self, time_unit='day', product_unit='curi'):
        """Print formatted comparison summary with specified units
        
        Parameters
        ----------
        time_unit : str
            Time unit ('second', 'minute', 'hour', 'day', 'month', 'year')
        product_unit : str
            Product unit ('gram', 'mole', 'becq', 'curi', 'atom', etc.)
        """
        try:
            df = self.get_comparison_dataframe(time_unit, product_unit)

            if df.empty:
                print("No data available for comparison")
                return
                
            print("\n" + "="*80)
            print("MULTI-TARGET COMPARISON SUMMARY")
            print(f"Time Unit: {time_unit} | Product Unit: {product_unit}")
            print("="*80)
            
            # Basic info comparison
            print("Basic Information:")
            basic_cols = ['case_name', 'product_count', 'time_unit', 'product_unit']
            basic_df = df[basic_cols]
            print(basic_df.to_string(index=False))
            
            # Product comparison - peak amounts
            print(f"\nPeak Amounts ({df['product_unit'].iloc[0] if not df.empty else 'N/A'}):")
            peak_cols = ['case_name'] + [col for col in df.columns if col.endswith('_peak_amount')]
            if len(peak_cols) > 1:
                peak_df = df[peak_cols]
                print(peak_df.to_string(index=False))
            
            # Product comparison - peak times
            print(f"\nPeak Times ({df['time_unit'].iloc[0] if not df.empty else 'N/A'}):")
            time_cols = ['case_name'] + [col for col in df.columns if col.endswith('_peak_time')]
            if len(time_cols) > 1:
                time_df = df[time_cols]
                print(time_df.to_string(index=False))
                
            print("="*80)
            
        except Exception as e:
            print(f"Error generating comparison summary: {e}")
            
    def export_comparison_csv(self, filename: str = None, time_unit='day', product_unit='curi'):
        """Export comparison DataFrame to CSV with specified units
        
        Parameters
        ----------
        filename : str, optional
            Output filename. If None, uses job name
        time_unit : str
            Time unit ('second', 'minute', 'hour', 'day', 'month', 'year')
        product_unit : str
            Product unit ('gram', 'mole', 'becq', 'curi', 'atom', etc.)
        """
        try:
            df = self.get_comparison_dataframe(time_unit, product_unit)

            if filename is None:
                filename = f"{self._job_name}_comparison.csv"
                
            csv_path = self._working_dir / filename
            df.to_csv(csv_path, index=False)
            print(f"Comparison data exported to: {csv_path}")
            
        except Exception as e:
            print(f"Error exporting comparison CSV: {e}")
            
    def get_case_results(self, case_name: str) -> dict:
        """Get results for a specific case"""
        if case_name not in self._results:
            raise ValueError(f"Case '{case_name}' not found in results")
        return self._results[case_name]
        
    def get_case_summary(self, case_name: str, time_unit='day', product_unit='curi') -> dict:
        """Get summary for a specific case with specified units
        
        Parameters
        ----------
        case_name : str
            Name of the target case
        time_unit : str
            Time unit ('second', 'minute', 'hour', 'day', 'month', 'year')
        product_unit : str
            Product unit ('gram', 'mole', 'becq', 'curi', 'atom', etc.)
            
        Returns
        -------
        dict
            Summary statistics for the specified case
        """
        if case_name not in self._results:
            raise ValueError(f"Case '{case_name}' not found in results")
        
        try:
            processed_results = Results()
            processed_results.set_units(product_unit)
            processed_results.set_times(time_unit)
            processed_results.store(self._results[case_name])
            return processed_results.get_summary()
        except Exception as e:
            return {"error": f"Failed to process case '{case_name}' with units {product_unit}/{time_unit}: {e}"}

    def get_case_results_object(self, case_name: str) -> Results:
        """Get Results object for a specific case for plotting and analysis
        
        Parameters
        ----------
        case_name : str
            Name of the target case
            
        Returns
        -------
        Results
            Results object with stored data for the specified case
        """
        if case_name not in self._results:
            raise ValueError(f"Case '{case_name}' not found in results")
            
        results_obj = Results()
        results_obj.store(self._results[case_name])
        return results_obj


# Module-level convenience functions for multi-target analysis
def create_multi_pwr_case(job_name: str = None) -> MTOrigenRI:
    """Create a multi-target PWR case"""
    case = MTOrigenRI()
    if job_name:
        case.set_job_name(job_name)
    case.reactor.set_type('PWR')
    case.set_fixed_neutron_flux(True)
    return case


def create_multi_candu_case(job_name: str = None) -> MTOrigenRI:
    """Create a multi-target CANDU case"""
    case = MTOrigenRI()
    if job_name:
        case.set_job_name(job_name)
    case.reactor.set_type('CANDU')
    case.set_fixed_neutron_flux(True)
    return case

if __name__ == "__main__":
    # Multi-target 분석
    multi_case = create_multi_pwr_case("mo_comparison")
    multi_case.product.add('Mo-99')

    # 여러 target case 추가
    target1 = Target()
    target1.unit('GRAMS')
    target1.add('Mo-98', 10.0)
    multi_case.add_target_case('case1', target1)

    target2 = Target()
    target2.unit('GRAMS') 
    target2.add('Mo-98', 20.0)
    multi_case.add_target_case('case2', target2)

    # 실행
    multi_case.scan_multiple_targets()

    # 특정 case 결과 플롯
    case1_results = multi_case.get_case_results_object('case1')
    case1_results.plot('Mo-99')