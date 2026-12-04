from mavenpy import load, retrieve
from parameters import DATA_DIR
import cdflib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import glob
level = ['l1','l2']


sensors = ['s1', 's2']

types = ['raw', 'cal']
particles = ['ion', 'elec']

look_dirs = ['f', 'r']


f_ion_flux_column_labels = ['20.1-21.5 keV/n,Ion', '21.6-23.0 keV/n,Ion',
       '23.0-24.4 keV/n,Ion', '24.4-27.2 keV/n,Ion', '27.2-30.0 keV/n,Ion',
       '30.1-34.3 keV/n,Ion', '34.3-39.9 keV/n,Ion', '40.0-47.0 keV/n,Ion',
       '47.0-57.0 keV/n,Ion', '57.0-69.8 keV/n,Ion', '69.7-86.7 keV/n,Ion',
       '86.8-109.4 keV/n,Ion', '109.1-138.9 keV/n,Ion',
       '138.8-177.2 keV/n,Ion', '177.5-228.5 keV/n,Ion',
       '228.7-295.3 keV/n,Ion', '295.4-384.6 keV/n,Ion',
       '385.0-501.0 keV/n,Ion', '500.5-653.5 keV/n,Ion',
       '653.5-856.5 keV/n,Ion', '856.5-1123.5 keV/n,Ion',
       '1124.0-1476.0 keV/n,Ion', '1478.0-1942.0 keV/n,Ion',
       '1935.0-2545.0 keV/n,Ion', '2549.0-3351.0 keV/n,Ion',
       '3350.0-4410.0 keV/n,Ion', '4405.0-5815.0 keV/n,Ion',
       '5820.0-7560.0 keV/n,Ion']

f_elec_flux_column_labels = ['20.3-21.7 keV,e', '21.8-23.2 keV,e', 
                             '23.2-24.6 keV,e', '24.7-27.5 keV,e', 
                             '27.6-30.4 keV,e', '30.4-34.8 keV,e', 
                             '34.8-40.6 keV,e', '40.6-47.8 keV,e', 
                             '47.9-57.9 keV,e', '57.9-70.9 keV,e', 
                             '70.9-88.3 keV,e', '88.4-111.5 keV,e', 
                             '111.8-142.2 keV,e', '141.4-180.6 keV,e',
                             '180.9-233.1 keV,e']



def retrieve_data_for_aurora_paper():

    instrument = 'sep'
    start_dates = ['2023-05-02', 
                   '2023-05-07', 
                   '2023-08-27',
                   '2024-03-15', 
                   '2024-05-15',
                   '2024-05-17',
                   '2024-06-14',
                   '2024-08-01']
    end_dates = ['2023-05-08', 
                 '2023-05-13', 
                 '2023-09-04', 
                 '2024-03-21', 
                 '2024-05-21',
                 '2024-05-23',
                 '2024-06-20',
                 '2024-08-07']
    level='l2'    
    dataset_name = 's(.*)-svy-full'

    for i in range(len(start_dates)):
        start_date = start_dates[i]
        end_date = end_dates[i]
        print("start_date: ", start_date)
        retrieve.sdc_retrieve(
            instrument=instrument, destination_dir=DATA_DIR,
            ext='cdf', level=level, coord='pl',
            dataset_name = dataset_name,
            start_date=start_date, end_date=end_date)


def retrieve_data():

    instrument = 'sep'
    start_date = '2024-05-10'
    end_date = '2024-05-25'
    level='l2'


    
    dataset_name = 's(.*)-svy-full'
    retrieve.sdc_retrieve(
        instrument=instrument, destination_dir=DATA_DIR,
        ext='cdf', level=level, coord='pl',
        dataset_name = dataset_name,
        start_date=start_date, end_date=end_date)



def explore_data():
    instrument = 'sep'
    start_date = '2024-03-19'
    end_date = '2024-03-19'
    level='l2'
    resolution = '30sec'
    cdf_file_1 = cdflib.CDF(DATA_DIR / "maven/data/sci/sep/l2/2015/03/mvn_sep_l2_s1-cal-svy-full_20150301_v04_r03.cdf")
    
    print(cdf_file_1.globalattsget())
    variables = cdf_file_1.cdf_info().zVariables
    print("Variables:", variables)
      
    timestamps = cdf_file_1.varget("epoch")
    quality_flags = cdf_file_1.varget('quality_flag')
    #unique, counts = np.unique(quality_flags, return_counts=True)
    #print("Unique Values:", unique)
    #print("Counts:", counts)

    attrs = cdf_file_1.varattsget('quality_flag')
    #print(attrs)
    #print(attrs['DEPEND_1'])    
    # info = cdf_file_1.cdf_info()
    # print(info.zVariables)
    attenuator_state = cdf_file_1.varget('attenuator_state')
    #print(attenuator_state)
    unique, counts = np.unique(attenuator_state, return_counts=True)
    #print("Unique Values:", unique)
    #print("Counts:", counts)


    df = pd.DataFrame(timestamps, columns=['timestamp'])
    df["attenuator"] = attenuator_state
    df["quality_flag"] = quality_flags
    df['datetime'] = pd.to_datetime(cdflib.cdfepoch.to_datetime(df['timestamp'].to_numpy()))
    print(df)



    print(df[(df.attenuator==1)])
    print(df[(df.attenuator==1) & (df.quality_flag==0)])

def load_maven_particle_flux(start_date, end_date, sensor):

    instrument = 'sep'
    level = 'l2'
    dataset_name = f'{sensor}-svy-full'
    processed = 'cal'
    start_year = start_date[0:4]
    start_month = start_date[5:7]
    start_date = datetime.strptime(start_date, "%Y-%m-%d")
    end_date = datetime.strptime(end_date, "%Y-%m-%d")

    delta = end_date - start_date 

    df_f_ion_list = []
    df_f_electron_list = []
    df_r_ion_list = []
    df_r_electron_list = []
    for i in range(delta.days + 1):
        day = start_date + timedelta(days=i)

        date = str(day)[:10].replace("-","")

        current_month = date[4:6]
        current_year = date[0:4]
        pattern = (
            f'maven/data/sci/{instrument}/{level}/{current_year}/{current_month}/'
            f'mvn_{instrument}_{level}_{sensor}-{processed}-svy-full_{date}_v*_r*.cdf'
        )

        (filename,) = DATA_DIR.glob(pattern)
        cdf_file = cdflib.CDF(DATA_DIR / filename)
        # variables = cdf_file.cdf_info().zVariables

        timestamps = cdf_file.varget('epoch')
        current_f_ion_flux = cdf_file.varget('f_ion_flux')
        current_f_electron_flux = cdf_file.varget('f_elec_flux')


        current_r_ion_flux = cdf_file.varget('r_ion_flux')
        current_r_electron_flux = cdf_file.varget('r_elec_flux')

        quality_flag = cdf_file.varget('quality_flag')



        attenuator_state = cdf_file.varget('attenuator_state')


        df_f_ion_flux = pd.DataFrame(current_f_ion_flux, columns=f_ion_flux_column_labels)
        df_f_ion_flux['epoch'] = timestamps
        df_f_ion_flux['datetime'] = pd.to_datetime(cdflib.cdfepoch.to_datetime(df_f_ion_flux['epoch'].to_numpy()))
        df_f_ion_flux['quality_flag'] = quality_flag
        df_f_ion_flux['attenuator_state'] = attenuator_state
        df_f_ion_flux = df_f_ion_flux.drop(['epoch'], axis=1)
        df_f_ion_list.append(df_f_ion_flux)


        df_f_electron_flux = pd.DataFrame(current_f_electron_flux, columns=f_elec_flux_column_labels)
        df_f_electron_flux['epoch'] = timestamps
        df_f_electron_flux['datetime'] = pd.to_datetime(cdflib.cdfepoch.to_datetime(df_f_electron_flux['epoch'].to_numpy()))
        df_f_electron_flux['quality_flag'] = quality_flag
        df_f_electron_flux['attenuator_state'] = attenuator_state
        df_f_electron_flux = df_f_electron_flux.drop(['epoch'], axis=1)
        df_f_electron_list.append(df_f_electron_flux)


        df_r_ion_flux = pd.DataFrame(current_r_ion_flux, columns=f_ion_flux_column_labels)
        df_r_ion_flux['epoch'] = timestamps
        df_r_ion_flux['datetime'] = pd.to_datetime(cdflib.cdfepoch.to_datetime(df_r_ion_flux['epoch'].to_numpy()))
        df_r_ion_flux['quality_flag'] = quality_flag
        df_r_ion_flux['attenuator_state'] = attenuator_state

        df_r_ion_flux = df_r_ion_flux.drop(['epoch'], axis=1)
        df_r_ion_list.append(df_r_ion_flux)


        df_r_electron_flux = pd.DataFrame(current_r_electron_flux, columns=f_elec_flux_column_labels)
        df_r_electron_flux['epoch'] = timestamps
        df_r_electron_flux['datetime'] = pd.to_datetime(cdflib.cdfepoch.to_datetime(df_r_electron_flux['epoch'].to_numpy()))
        df_r_electron_flux['quality_flag'] = quality_flag
        df_r_electron_flux['attenuator_state'] = attenuator_state
        df_r_electron_flux = df_r_electron_flux.drop(['epoch'], axis=1)
        df_r_electron_list.append(df_r_electron_flux)


        # energies = cdf_file.varget('f_elec_energy')
        # denergies = cdf_file.varget('f_elec_denergy')
        # print(energies.shape, energies)
        # print(denergies)

    combined_ion_f = pd.concat(df_f_ion_list, ignore_index=True)
    combined_electron_f = pd.concat(df_f_electron_list, ignore_index=True)
    combined_ion_r = pd.concat(df_r_ion_list, ignore_index=True)
    combined_electron_r = pd.concat(df_r_electron_list, ignore_index=True)
    return combined_ion_f, combined_electron_f, combined_ion_r, combined_electron_r
    

def load_maven_data():
    instrument = 'sep'
    level = 'l2'
    sensor = 's1'
    dataset_name = f'{sensor}-svy-full'
    variable = 'f_ion_flux'
    processed = 'cal'
    start_date = '2015-03-01'
    end_date = '2015-03-01'
    start_year = start_date[0:4]
    start_month = start_date[5:7]
    start_date = datetime.strptime(start_date, "%Y-%m-%d")
    end_date = datetime.strptime(end_date, "%Y-%m-%d")


    delta = end_date - start_date 

    for i in range(delta.days + 1):
        day = start_date + timedelta(days=i)
        date = str(day)[:11].replace("-","")
        filename = f'maven/data/sci/{instrument}/{level}/{start_year}/{start_month}/' \
        f'mvn_{instrument}_{level}_{sensor}-{processed}-svy-full_{date}_v04_r03.cdf'

        cdf_file = cdflib.CDF(DATA_DIR / filename)
        variables = cdf_file.cdf_info().zVariables
        print("Variables:", variables)


        timestamps = cdf_file.varget('epoch')
        fluxes = cdf_file.varget(variable)
        df_f_ion_flux = pd.DataFrame(fluxes, columns=ion_energy_channel_names)
        df_f_ion_flux['epoch'] = timestamps
        df_f_ion_flux['datetime'] = pd.to_datetime(cdflib.cdfepoch.to_datetime(df_f_ion_flux['epoch'].to_numpy()))
    
    
    df_f_ion_flux.drop(['epoch'], axis=1)
    """
    cdf_file_1 = cdflib.CDF(DATA_DIR / "maven/data/sci/sep/l2/2015/03/mvn_sep_l2_s1-cal-svy-full_20150301_v04_r03.cdf")
    timestamps = cdf_file_1.varget('epoch')
    print(timestamps)

    fluxes = cdf_file_1.varget('f_ion_flux')

    variables = cdf_file_1.cdf_info().zVariables
    print("Variables:", variables)
    print(fluxes)
    print(np.shape(fluxes))
    print(np.shape(timestamps))
    print(type(fluxes))
    ar_attrs = cdf_file_1.varattsget('epoch')
    print(ar_attrs)

    df_f_ion_flux = pd.DataFrame(fluxes, columns=ion_energy_channel_names)
    df_f_ion_flux['epoch'] = timestamps
    df_f_ion_flux['datetime'] = pd.to_datetime(cdflib.cdfepoch.to_datetime(df_f_ion_flux['epoch'].to_numpy()))
    df_f_ion_flux.drop(['epoch'], axis=1)
    return df_f_ion_flux
    """
        #start_year = start_date[0:4]
    #start_month = start_date[5:7]
    #start_day = start_date[-2:]


    #end_year = end_date[0:4]
    #end_month = end_date[5:7]
    #end_day = end_date[-2:]

if __name__ == "__main__":
    
    retrieve_data()
    # load_maven_data()
    #explore_data()
    #retrieve_data_for_aurora_paper()
    # start_date = '2024-03-17'
    # end_date = '2024-03-18'
    start_date =  datetime.strptime("2024-03-17 06:45:00", "%Y-%m-%d %H:%M:%S")
    end_date = datetime.strptime("2024-03-19 06:45:00", "%Y-%m-%d %H:%M:%S")
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    
    
    sensor = 's1'
    combined_ion_f, combined_electron_f, combined_ion_r, combined_electron_r =load_maven_particle_flux(start_str, end_str, sensor)
    print(combined_electron_f)
    print(combined_electron_f.columns)