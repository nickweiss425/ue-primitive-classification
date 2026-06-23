"""
merge the two raw shimmer sensor exports onto one shared timeline.

this picks a master sensor based on the overlapping recording window, aligns the
other sensor to that timeline, renames the raw shimmer columns, and writes
merged.csv for later syncing with video.
"""

import numpy as np
import pandas as pd
import os

def merge_and_clean_sensor_data(data_path: str, sensor_names: list, output_path: str):
    """merge the two sensor files and save a cleaned merged.csv file."""
    # identify the master and nonmaster sensors to aid in syncing
    sensor_dict = get_master_nonmaster_sensors(data_path, sensor_names)
    master_sensor = sensor_dict["master"]
    nonmaster_sensor = sensor_dict["nonmaster"]

    sensor_dfs = sensor_dict["dataframes"]
    df_master = sensor_dfs[master_sensor]
    df_nonmaster = sensor_dfs[nonmaster_sensor]

    # merge the two dataframes into one df
    merged = merge_sensor_data(df_master=df_master, 
                        t_master=f'Shimmer_{master_sensor}_TimestampSync_Unix_CAL',
                        master_name=master_sensor, 
                        df_other=df_nonmaster,
                        t_other=f'Shimmer_{nonmaster_sensor}_TimestampSync_Unix_CAL',
                        other_name=nonmaster_sensor,
                        tolerance=3, # ms (timestamps are Unix ms)
                        keep_other_time=False
                        )

    # convert timestamp to relative time (seconds)
    if f'Shimmer_{master_sensor}_TimestampSync_Unix_CAL' in merged.columns:
        merged['Time (s)'] = (merged[f'Shimmer_{master_sensor}_TimestampSync_Unix_CAL'] - merged[f'Shimmer_{master_sensor}_TimestampSync_Unix_CAL'].iloc[0]) / 1000

    # check match rate using the nonmaster timestamp column presence after merge
    nonmaster_any_col = f"Shimmer_{nonmaster_sensor}_Accel_LN_X_CAL"
    match_rate = 1.0 - merged[nonmaster_any_col].isna().mean()
    print(f"Nonmaster match rate: {match_rate:.3f}")

    # drop unwanted columns
    drop_cols = []
    for sensor_id in sensor_names:
        drop_cols.append(f"Shimmer_{sensor_id}_Battery_CAL")
        drop_cols.append(f"Shimmer_{sensor_id}_ECG_EMG_Status1_CAL")
        drop_cols.append(f'Shimmer_{sensor_id}_TimestampSync_Unix_CAL')
    merged = merged.drop(columns=[c for c in drop_cols if c in merged.columns], errors='ignore')

    rename_map = {}
    for sensor_id in sensor_names:
        rename_map.update({
            f'Shimmer_{sensor_id}_Accel_LN_X_CAL': f'{sensor_id}_AccelX',
            f'Shimmer_{sensor_id}_Accel_LN_Y_CAL': f'{sensor_id}_AccelY',
            f'Shimmer_{sensor_id}_Accel_LN_Z_CAL': f'{sensor_id}_AccelZ',
            f'Shimmer_{sensor_id}_EMG_CH1_24BIT_CAL': f'{sensor_id}_EMG1',
            f'Shimmer_{sensor_id}_EMG_CH2_24BIT_CAL': f'{sensor_id}_EMG2',
            f'Shimmer_{sensor_id}_Gyro_X_CAL': f'{sensor_id}_GyroX',
            f'Shimmer_{sensor_id}_Gyro_Y_CAL': f'{sensor_id}_GyroY',
            f'Shimmer_{sensor_id}_Gyro_Z_CAL': f'{sensor_id}_GyroZ',
            f'Shimmer_{sensor_id}_Mag_X_CAL': f'{sensor_id}_MagX',
            f'Shimmer_{sensor_id}_Mag_Y_CAL': f'{sensor_id}_MagY',
            f'Shimmer_{sensor_id}_Mag_Z_CAL': f'{sensor_id}_MagZ',
        })
    merged = merged.rename(columns=rename_map)

    # save to csv
    merged.to_csv(os.path.join(output_path,"merged.csv"), index=False)



def merge_sensor_data(
    df_master: pd.DataFrame,
    t_master: str,
    master_name: str,
    df_other: pd.DataFrame,
    t_other: str,
    other_name: str,
    tolerance: float = 2,   # milliseconds
    keep_other_time: bool = False
    ) -> pd.DataFrame:
        """
    align the nonmaster sensor to the master sensor timeline.

    nearest-neighbor matching is done with pandas merge_asof and a millisecond
    tolerance, so unmatched samples stay as missing values.
    """
        # safety: merge_asof requires sorted keys
        left = df_master.sort_values(t_master).reset_index(drop=True)

        # check to make sure event marker column exists
        event_marker_master_col = f'Shimmer_{master_name}_Event_Marker_CAL'

        if event_marker_master_col not in left.columns:
                raise ValueError(
                    f"Master sensor '{master_name}' does not contain an event marker column"
                )
        # rename the master event marker column to a general name
        left = left.rename(columns={f'Shimmer_{master_name}_Event_Marker_CAL': 'Event_Marker'})

        right = df_other.sort_values(t_other).reset_index(drop=True)
        event_marker_other_col = f'Shimmer_{other_name}_Event_Marker_CAL'
        if event_marker_other_col not in right.columns:
                raise ValueError(
                    f"Other sensor '{other_name}' does not contain an event marker column"
                )
        right = right.drop(columns=[event_marker_other_col])
        
        merged = pd.merge_asof(
            left,
            right,
            left_on=t_master,
            right_on=t_other,
            direction='nearest',
            tolerance=tolerance,
        )

        if not keep_other_time and t_other in merged.columns:
            merged = merged.drop(columns=[t_other])


        return merged



def get_master_nonmaster_sensors(data_path: str, sensor_names: list):
    """load both sensor csv files and choose which one should be the master."""
    if len(sensor_names) != 2:
        raise ValueError(f"Expected exactly 2 sensors, got {len(sensor_names)}: {sensor_names}")


    # dictionary to hold sensor name and dataframe associated
    dfs = {}
    latest_starting_time = None
    earliest_ending_time = None

    for sensor in sensor_names:
        csv_file = os.path.join(data_path, f"{sensor}.csv")
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Missing sensor file: {csv_file}")
        
        # read the raw data from each sensor
        df_raw = pd.read_csv(csv_file, sep='\t', skiprows=1)
        df_raw = df_raw.drop(columns=[col for col in df_raw.columns if "Unnamed" in col], errors='ignore')


        # first row contains units - remove it and reset index
        df = df_raw.iloc[1:].reset_index(drop=True)

        # convert all columns to numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        tcol = f'Shimmer_{sensor}_TimestampSync_Unix_CAL'
        if tcol not in df.columns:
            raise KeyError(
                f"Expected timestamp column '{tcol}' not found in {csv_file}. "
                "Export format may have changed."
            )

        # fail loudly if timestamps contain missing values
        if df[tcol].isna().any():
            raise ValueError(
                f"Timestamp column '{tcol}' in {csv_file} contains NaNs. "
                "This indicates a corrupted or incomplete export and should be fixed manually."
            )
        # add df to dictionary
        dfs[sensor] = df

        # get starting and ending time for sensor
        starting_time = float(df.iloc[0][tcol])
        ending_time = float(df.iloc[-1][tcol])
        
        # keep track of which sensor has the latest starting time and earliest ending time, update if necessary
        if latest_starting_time is None or starting_time > latest_starting_time:
            latest_starting_time = starting_time
            latest_start_sensor = sensor
        
        if earliest_ending_time is None or ending_time < earliest_ending_time:
            earliest_ending_time = ending_time
            earliest_end_sensor = sensor
    
    # we now want to define one sensor as the reference point (master)
    master_sensor = None

    # if one sensor has both the latest start and earliest end (tightest window), define it as master
    if earliest_end_sensor == latest_start_sensor:
        master_sensor = earliest_end_sensor
    # otherwise, the sensor with the latest starting time is the master sensor clipped to match the earliest ending time
    else:
        latest_start_df = dfs[latest_start_sensor]
        dfs[latest_start_sensor] = latest_start_df[latest_start_df[f'Shimmer_{latest_start_sensor}_TimestampSync_Unix_CAL'] <= earliest_ending_time]
        master_sensor = latest_start_sensor

    # define the other sensor to be the nonmaster
    nonmaster_sensor = None
    for sensor in sensor_names:
        if sensor != master_sensor:
            nonmaster_sensor = sensor
    
    return {
        "dataframes": dfs,
        "master": master_sensor,
        "nonmaster": nonmaster_sensor
    }
