import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.io import loadmat
from matplotlib.colors import LogNorm
import seaborn as sns

from parameters import FIGURE_DIR
from read_mavenpy import load_maven_particle_flux

from datetime import datetime, timedelta, timezone

def matlab_datenum_to_utc(dn):
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=dn - 719529)

FONTSIZE_AXES_TICKS = 10
FONTSIZE_AXES_LABELS = 10


obs_times = [
        datetime.strptime("2023-05-05 18:35:00", "%Y-%m-%d %H:%M:%S"),
        datetime.strptime("2023-05-10 22:56:00", "%Y-%m-%d %H:%M:%S"),
        datetime.strptime("2023-09-01 21:04:00", "%Y-%m-%d %H:%M:%S"),
        datetime.strptime("2024-03-18 06:45:00", "%Y-%m-%d %H:%M:%S"), # detection
    datetime.strptime("2024-05-18 00:33:00", "%Y-%m-%d %H:%M:%S"), # detection
    datetime.strptime("2024-05-20 01:15:00", "%Y-%m-%d %H:%M:%S"),
    datetime.strptime("2024-06-17 18:00:00", "%Y-%m-%d %H:%M:%S"),
    datetime.strptime("2024-08-04 00:21:00", "%Y-%m-%d %H:%M:%S"),
] #  Actual observation times 


 
donki_peak_times = [
        datetime.strptime("2023-05-05 21:00:00", "%Y-%m-%d %H:%M:%S"),
        datetime.strptime("2023-05-10 13:00:00", "%Y-%m-%d %H:%M:%S"),
        datetime.strptime("2023-09-01 17:00:00", "%Y-%m-%d %H:%M:%S"),
        datetime.strptime("2024-03-18 04:00:00", "%Y-%m-%d %H:%M:%S"), # detection
    datetime.strptime("2024-05-17 17:00:00", "%Y-%m-%d %H:%M:%S"), # detection
    datetime.strptime("2024-05-19 12:00:00", "%Y-%m-%d %H:%M:%S"),
    datetime.strptime("2024-06-16 18:00:00", "%Y-%m-%d %H:%M:%S"),
    datetime.strptime("2024-08-04 00:00:00", "%Y-%m-%d %H:%M:%S"),
] 



def plot_stack_maven_mex():

    print("yay")
def plot_stack_aurora_attempts():
    count=0
    sensor = 's1'

    for date in obs_times:
        donki_predict_date = donki_peak_times[count]
        count += 1
        current_date = date
        print(current_date)

        df_mex = read_mex_data()
        start_date = current_date - pd.Timedelta(days=2)
        end_date = current_date + pd.Timedelta(days=2)

        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        df_ion_f, df_electron_f, df_ion_r, df_electron_r= load_maven_particle_flux(start_date=start_str, end_date=end_str, 
                                      sensor=sensor)


 
        df_ion_f = df_ion_f[(df_ion_f['datetime']>=start_date) & (df_ion_f['datetime'] <= end_date)]
        df_electron_f = df_electron_f[(df_electron_f['datetime']>=start_date) & (df_electron_f['datetime'] <= end_date)]
        df_mex = df_mex[(df_mex['datetime']>=start_date) & (df_mex['datetime'] <= end_date)]
        df_ion_f = df_ion_f.reset_index(drop=True)
        df_electron_f = df_electron_f.reset_index(drop=True)
        df_mex = df_mex.reset_index(drop=True)

        df_ion_f = df_ion_f.set_index('datetime')
        df_electron_f = df_electron_f.set_index('datetime')
        df_mex = df_mex.set_index('datetime')

        df_ion_f = df_ion_f[df_ion_f.quality_flag == 0]
        df_electron_f = df_electron_f[df_electron_f.quality_flag == 0]
        df_ion_f = df_ion_f.drop(columns=["quality_flag", "attenuator_state"])
        df_electron_f = df_electron_f.drop(columns=["quality_flag", "attenuator_state"])

        df_ion_f = df_ion_f.dropna()
        df_electron_f = df_electron_f.dropna()
        fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)

        x_ion = df_ion_f.index
        y_ion = np.arange(df_ion_f.shape[1])
        mesh = axes[0].pcolormesh(x_ion, y_ion, df_ion_f.T.to_numpy(),
                                cmap="nipy_spectral", norm=LogNorm(vmin=0.01, vmax=1e4), shading="nearest")

        x_el = df_electron_f.index
        y_el = np.arange(df_electron_f.shape[1])


        axes[1].pcolormesh(x_el, y_el, df_electron_f.T.to_numpy(),
                        cmap="nipy_spectral", norm=LogNorm(vmin=0.01, vmax=1e4), shading="nearest")

        axes[2].scatter(df_mex.index, df_mex["proton_density"], label=r'$H^+$')
        axes[2].scatter(df_mex.index, df_mex["alpha_density"], label=r'$He^{2+}$')


        axes[2].axhline(15,
                linestyle='solid',
                color='green',
                label='Criteria')
        axes[2].set_yscale("log")
        axes[2].set_ylim([1e-2, 1e2])


        axes[3].scatter(df_mex.index, df_mex["proton_speed"], label=r'$H^+$')
        axes[3].scatter(df_mex.index, df_mex["alpha_speed"], label=r'$He^{2+}$')

        axes[3].axhline(550,
                linestyle='solid',
                color='green',
                label='Criteria')
        
        axes[3].set_ylim([0, 1000])

        axes[4].scatter(df_mex.index, df_mex["proton_temperature"], label=r'$H^+$')
        
        axes[4].scatter(df_mex.index, df_mex["alpha_temperature"], label=r'$He^{2+}$')
        axes[4].axhline(200000,
                linestyle='solid',
                color='green',
                label='Criteria')
        axes[4].set_yscale("log")
        axes[4].set_ylim([1e3, 1e7])


        for ax in axes:
            ax.axvline(x=current_date,
                    linestyle='solid',
                    color='black',
                    label='')
            
            ax.axvline(x=donki_predict_date,
                    linestyle='dashed',
                    color='black',
                    label='')

        if count == 6:
            donki_date = datetime.strptime("2024-05-20 12:00:00", "%Y-%m-%d %H:%M:%S"),
            ax.axvline(x=donki_date,
                    linestyle='dashed',
                    color='black',
                    label='')

        if count == 7:
            donki_date = datetime.strptime("2024-06-17 06:00:00", "%Y-%m-%d %H:%M:%S"),
            ax.axvline(x=donki_date,
                    linestyle='dashed',
                    color='black',
                    label='')

        cax = axes[0].inset_axes([1.02, -1, 0.02, 2])   # [x, y, width, height] in axes coords
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label(r"$1/\mathrm{sec} \cdot \mathrm{cm}^2 \cdot \mathrm{ster} \cdot \mathrm{KeV}$")

        fig.subplots_adjust(right=0.9)   # leave room on the right so it isn't clipped


        ion_upper_bounds = [float(col.split('-')[1].split()[0]) for col in df_ion_f.columns]
        # Date ticks: one major tick per day at midnight
        #axes[2].xaxis.set_major_locator(mdates.DayLocator())
        #axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        #axes[2].set_xlim(start_date, end_date)


        ion_axis_ticks = ion_upper_bounds[::3]
        ion_tick_indices = [i for i, value in enumerate(ion_upper_bounds) if value in ion_axis_ticks]
        ion_tick_labels = [int(value) if value.is_integer() else value for value in ion_axis_ticks]  
        axes[0].set_yticks(ion_tick_indices)
        axes[0].set_yticklabels(ion_tick_labels, fontsize=FONTSIZE_AXES_TICKS)

        electron_upper_bounds = [float(col.split('-')[1].split()[0]) for col in df_electron_f.columns]

        electron_axis_ticks = electron_upper_bounds[::2]

        electron_tick_indices = [i for i, value in enumerate(electron_upper_bounds) if value in electron_axis_ticks]
        electron_tick_labels =  [int(value) if value.is_integer() else value for value in electron_axis_ticks] 
    
        axes[1].set_yticks(electron_tick_indices)
        axes[1].set_yticklabels(electron_tick_labels, fontsize=FONTSIZE_AXES_TICKS)
        axes[0].tick_params(which='major', axis='y', length=10)  
        axes[0].tick_params(which='minor', axis='y', length=6) 

        axes[1].tick_params(which='major', axis='y', length=10)  
        axes[1].tick_params(which='minor', axis='y', length=6) 


        axes[0].set_ylabel('Ion energy [keV]', fontsize=FONTSIZE_AXES_LABELS)
        axes[1].set_ylabel('Electron energy [keV]', fontsize=FONTSIZE_AXES_LABELS)
        axes[2].set_ylabel('Number density [cm^-3]', fontsize=FONTSIZE_AXES_LABELS)
        axes[3].set_ylabel('Bulk speed [km/s]', fontsize=FONTSIZE_AXES_LABELS)
        axes[4].set_ylabel('Temperature [K]', fontsize=FONTSIZE_AXES_LABELS)
        axes[4].set_xlabel('Date', fontsize=FONTSIZE_AXES_LABELS)
        axes[2].legend(loc='upper left')
        axes[3].legend(loc='upper left')
        axes[4].legend(loc='upper left')


        axes[2].grid()
        axes[3].grid()
        axes[4].grid()
        axes[3].tick_params(
            right=True,
            labelright=True,

        )

        axes[3].yaxis.set_label_position("right")

        plt.subplots_adjust(left=0.1, bottom=0.05, 
                            hspace=0.1)

        fig.suptitle(f'Attempt #{count}',
                    fontsize=18,
                    y=0.91)

        plt.savefig(f'{FIGURE_DIR}/attempt_{count}_paper_figure.png', 
                            dpi=300, transparent=False)
        plt.close()






def read_mex_data():

    path = "files/"
    #df = pd.read_csv(path + 'MEXswLatest.mat')

    data = loadmat(path + 'MEXswLatest.mat')
    #print(data.keys())          # variables stored in the file
    time = data["time"]               # access a variable by name
    proton_density = data["NH"]
    alpha_density = data["NA"]
    proton_speed = data["VH"]
    alpha_speed = data["VA"]
    proton_temperature = data["TH"]
    alpha_temperature = data["TA"]
    t = np.datetime64("1970-01-01T00:00:00") + ((time - 719529) * 86400e3).astype("timedelta64[ms]")


    df = pd.DataFrame({ "datetime": t.ravel(),
                       "proton_density": proton_density.ravel(),
                       "alpha_density": alpha_density.ravel(),
                       "proton_speed": proton_speed.ravel(),
                       "alpha_speed": alpha_speed.ravel(),
                       "proton_temperature": proton_temperature.ravel(),
                       "alpha_temperature": alpha_temperature.ravel()
    })
    return df

if __name__ == "__main__":

    # df =read_mex_data()
    # df = read_maven_sep_data()
    # print(df.columns)
    plot_stack_aurora_attempts()
    # test_plot()
    # single_figure()