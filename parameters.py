
FONTSIZE_AXES_LABELS = 16
FONTSIZE_AXES_TICKS = 14
FONTSIZE_TITLE=18

color_ion_low = '#4daf4a' #"green"
color_ion_high = '#377eb8' #"blue"
color_electron_low = '#ff7f00' #"orange"
color_electron_high = '#e41a1c' #"red"
colors_list = [color_ion_low, 
                color_ion_high, 
                color_electron_low, 
                color_electron_high]

from paths import get_project_root, get_data_dir


DATA_DIR = get_data_dir()
FIGURE_DIR = get_project_root() / "figures/"

