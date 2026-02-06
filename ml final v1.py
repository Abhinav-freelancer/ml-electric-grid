import pandas as pd
# To display all column:
pd.set_option('display.max_columns', None)

# To supress warnings during the run:
import warnings
warnings.filterwarnings('ignore')
df = pd.read_csv("data/train.csv")

df['timestamp'] = pd.to_datetime(df['timestamp'])


df.head()
df.shape
# Checking null values

df.isna().sum()
# # Converting temp from C to K:

# df['ambient_temperature'] = df['ambient_temperature'] + 273
# df['nc1_inside_temp'] = df['nc1_inside_temp'] + 273
# df['nacelle_temp'] = df['nacelle_temp'] + 273

# Powers:

df['apparent_power'] = (df['active_power_raw']**2 + df['reactive_power']**2)**0.5
# df['power_factor'] = df['active_power_raw']/df['apparent_power']

df['apparent_power_by_converter'] = (df['active_power_calculated_by_converter']**2 + df['reactice_power_calculated_by_converter']**2)**0.5
# df['power_factor_by_converter'] = df['active_power_calculated_by_converter']/df['apparent_power_by_converter']

df['power_diff'] =  df['grid_power10min_average'] - df['apparent_power_by_converter']

# df['power_sum'] = df['active_power_raw'] + df['reactive_power']
# df['power_sum_by_converter'] = df['active_power_calculated_by_converter'] + df['reactice_power_calculated_by_converter']

df['power_frm_wind_speed'] = (df['wind_speed_raw']**3)/df['ambient_temperature']                       #Generate power directly proportional to v**3

# Wind speed:

df['wind_speed_frm_raw_power'] = (df['ambient_temperature'] * df['active_power_raw'])**(1/3)
df['wind_speed_frm_apparent_power'] = (df['ambient_temperature'] * df['apparent_power'])**(1/3)
df['wind_speed_frm_avg_power'] = (df['ambient_temperature'] * df['grid_power10min_average'])**(1/3)

# df['wind_speed_frm_power_sum'] = (df['ambient_temperature'] * df['power_sum'])**(1/3)
# df['wind_speed_frm_power_sum_by_converter'] = (df['ambient_temperature'] * df['power_sum_by_converter'])**(1/3)

import numpy as np

df['cos_wind_direction'] = np.cos(np.radians(df['wind_direction_raw']))
df['wind_velocity'] = df['wind_speed_raw'] * df['cos_wind_direction']

df['resultant_wind_speed'] = (df['wind_speed_raw']**2 + df['wind_speed_turbulence']**2)**0.5
df['resultant_wind_velocity'] = df['resultant_wind_speed'] * df['cos_wind_direction']

df['frictional_factor'] = df['generator_speed']**2                                                     #Frictional force directly proportional to omega**2

df['diff_active_power'] = df['active_power_raw'] - df['active_power_calculated_by_converter']         #Difference btw. input & output of convertor
df['diff_reactive_power'] = df['reactive_power'] - df['reactice_power_calculated_by_converter']       #Difference btw. input & output of convertor
df['diff_nacelle_temp'] = df['nc1_inside_temp'] - df['nacelle_temp']                                  #Difference between inside and outside nacelle temp

# Phase angle between active and reactive power:

df['phase_angle'] = np.arctan(df['reactive_power']/df['active_power_raw'])
# df['phase_angle_by_converter'] = np.arctan(df['reactice_power_calculated_by_converter']/df['active_power_calculated_by_converter'])
dict_turbine_x = {}
dict_turbine_y = {}
# dict_scaler = {}

for turbine_id, data in df.groupby('turbine_id'):
    data = data.sort_values(by = 'timestamp', ascending = True)
    data = data.set_index('timestamp', drop = True)
    data = data.drop(['turbine_id'], axis =1)
    
    dict_turbine_y[turbine_id] = data['Target']
    dict_turbine_x[turbine_id] = data.drop('Target', axis = 1)
# Uncomment below code to remove extreme values based on z score after scaling:
    
# for key in dict_turbine_x.keys():
#     from sklearn.preprocessing import MinMaxScaler, RobustScaler, PowerTransformer, StandardScaler

#     dict_scaler[key] = StandardScaler()
#     dict_turbine_x[key] = pd.DataFrame(dict_scaler[key].fit_transform(dict_turbine_x[key]), columns = dict_turbine_x[key].columns, index = dict_turbine_x[key].index)
    
# for key in dict_turbine_x.keys():
#     from scipy import stats
#     import numpy as np
    
#     data = pd.concat([dict_turbine_x[key], dict_turbine_y[key]], axis = 1)
#     data = data.dropna()
#     data = data[(np.abs(stats.zscore(data)) < 3.5).all(axis = 1)]
    
#     dict_turbine_y[key] = data['Target']
#     dict_turbine_x[key] = data.drop('Target', axis = 1)
# All turbine's name as keys:

dict_turbine_x.keys()
# Anomaly detection using PCA transformation then reconstruction;
# Can be used to eliminate extreme/random values from the sensors:

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.preprocessing import PowerTransformer

def get_anomaly_scores(df_original, df_restored):
        loss = np.sum((np.array(df_original) - np.array(df_restored)) ** 2, axis=1)
        loss = pd.Series(data=loss, index=df_original.index)
        return loss

for key in dict_turbine_x.keys():
    df2 = dict_turbine_x[key]
    
    scaler = PowerTransformer()
    df2 = pd.DataFrame(scaler.fit_transform(df2), columns = df2.columns, index = df2.index)
    
    n_components = min(df2.shape[0], df2.shape[1]) - 1
    if n_components > 0:
        pca = PCA(n_components = n_components, random_state = 6)
        df_pca = pd.DataFrame(pca.fit_transform(df2), index=df2.index)
        df_restored = pd.DataFrame(pca.inverse_transform(df_pca), index = df_pca.index)

        dict_turbine_x[key]['reconstruction_error'] = get_anomaly_scores(df2, df_restored)
    else:
        dict_turbine_x[key]['reconstruction_error'] = 0


# To remove data with extreme pca_reconstruction_error:

for key in dict_turbine_x.keys():
    from scipy import stats
    import numpy as np
    
    data = pd.concat([dict_turbine_x[key], dict_turbine_y[key]], axis = 1)
    
    # Only filter if reconstruction_error has variation, otherwise keep all rows
    if 'reconstruction_error' in data.columns:
        recon_std = data['reconstruction_error'].std()
        if recon_std > 0:  # Only filter if there's variation
            data = data[(np.abs(stats.zscore(data['reconstruction_error'])) < 3.5)]
        # else: keep all rows if reconstruction_error is constant
    
    dict_turbine_y[key] = data['Target']
    dict_turbine_x[key] = data.drop(['reconstruction_error', 'Target'], axis = 1)

for key in dict_turbine_x.keys():
    df2_x = dict_turbine_x[key]
    df2_y = dict_turbine_y[key]

    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize = (25, 3))
    
    y = 'ambient_temperature'                             #Replace y with any feature to visualize

#     ax2 = ax1.twinx()
#     ax3 = ax1.twinx()

    ax1.scatter( df2_x.index, df2_x[y][:], label = y, color = 'grey', alpha = 0.1)
    ax1.plot( df2_x.index, df2_x[y].rolling(250).mean(), label = 'moving_average', color = 'red', alpha = 0.8)

    ax1.axhline(y = df2_x[y].quantile(q = 0.50), color = 'y', linestyle = ':')
    ax1.axhline(y = df2_x[y].quantile(q = 0.005), color = 'b', linestyle = '--')
    ax1.axhline(y = df2_x[y].quantile(q = 0.995), color = 'b', linestyle = '--')
    
    ax1.title.set_text(key)
    ax1.legend()

# plt.show()  # Commented to prevent hanging
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
# from cuml.manifold import TSNE
from sklearn.cluster import KMeans
from hdbscan import flat
import matplotlib.pyplot as plt

dict_scaler_minmax = {}
dict_kmean = {}
dict_hbds = {}

for key in dict_turbine_x.keys():
    # Select features to be used for clustering:
    df2 = dict_turbine_x[key]
    
    # Skip if no data left:
    if len(df2) == 0:
        print(f'Skipping {key} - no data left after filtering')
        dict_turbine_x[key]['hdbscan'] = pd.Series(dtype='int')
        dict_turbine_x[key]['kmean'] = pd.Series(dtype='int')
        dict_turbine_x[key]['kmean_2'] = pd.Series(dtype='int')
        dict_turbine_x[key]['hdbscan_2'] = pd.Series(dtype='int')
        continue
    
    df2 = df2[['ambient_temperature', 'wind_direction_raw', 'wind_speed_turbulence', 'wind_speed_raw']]
    
    # Scaling before clustering:
    dict_scaler_minmax[key] = MinMaxScaler()
    df2 = pd.DataFrame(dict_scaler_minmax[key].fit_transform(df2), columns = df2.columns, index = df2.index)
    
    # KMean clusttering:
    if len(df2) < 2:
        print(f"Skipping KMeans for {key} - insufficient samples ({len(df2)} < 2)")
        pred_km = np.zeros(len(df2), dtype=int)
    else:
        dict_kmean[key] = KMeans(n_clusters = 2, n_init = 25, max_iter = 600, tol = 5e-3)
        dict_kmean[key].fit(df2)
        pred_km = dict_kmean[key].labels_
    
    # HBDSCAN clusterring:
    try:
        dict_hbds[key] = flat.HDBSCAN_flat(df2, n_clusters = 2, cluster_selection_method = 'eom',
                                           min_cluster_size = 2000, min_samples = 6,
                                           allow_single_cluster = False,
                                           prediction_data = True)
        pred_hbds = dict_hbds[key].labels_
    except:
        print('HDBSCAN failed for -->', key)
        # If HDBSCAN fails to form two clusters then use Kmean
        pred_hbds = pred_km
    
    # Save labels:
    dict_turbine_x[key]['hdbscan'] = pred_hbds
    dict_turbine_x[key]['kmean'] = pred_km
    
# #     Uncomment below to visualize clusttering:
    
# #     t-SNE plot:
#     tsne = TSNE(random_state = 6, 
#                 n_components = 2, perplexity = 30, 
#                 early_exaggeration = 25, late_exaggeration = 15, 
#                 learning_rate = 50, n_iter = 2000, 
#                 method = 'barnes_hut', exaggeration_iter = 250)
#     df_tsne = tsne.fit_transform(df2)
    
# #     Extracting months from timestamp to validate clusterring (Note: months will not be used, it is just for comparision):
#     months = pd.Series(df2.index).dt.month
#     bins = [0, 3, 8, 12]
#     labels = [0, 1, 2]
#     seasons = pd.cut(months, bins = bins, labels = labels, ordered = False)
    
# #     Plotting Clusttering results:
#     fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize = (20, 5))
#     fig.suptitle(key)
    
#     ax1.scatter(df_tsne[:,0], df_tsne[:,1], c = seasons, s = 0.5, label = 't-SNE')
#     ax2.scatter(df_tsne[:,0], df_tsne[:,1], c = pred_km, s = 0.5, label = 'Kmean')
#     ax3.scatter(df_tsne[:,0], df_tsne[:,1], c = pred_hbds, s = 0.5, label = 'HBDSCAN')
    
#     ax1.legend()
#     ax2.legend()
#     ax3.legend()
    
#     plt.show()
# To set label 1 for hot season and label 0 for other seasons: 

for key in dict_turbine_x.keys():
    if len(dict_turbine_x[key]) == 0 or 'hdbscan' not in dict_turbine_x[key].columns:
        continue
    try:
        idx = dict_turbine_x[key].groupby(['hdbscan'])['ambient_temperature'].agg(mean = 'mean')[-2:].sort_values(by = 'mean').index
        if len(idx) > 0 and idx[0] == 1:
            dict_turbine_x[key]['hdbscan'] = np.where(dict_turbine_x[key]['hdbscan'] == -1, dict_turbine_x[key]['hdbscan'], 1 - dict_turbine_x[key]['hdbscan'])
    except:
        pass

# To impute the noise labels (-1) in hdbscan with kmean labels: 

for key in dict_turbine_x.keys():
    if len(dict_turbine_x[key]) == 0 or 'hdbscan' not in dict_turbine_x[key].columns:
        continue
    try:
        m = dict_turbine_x[key].groupby(['hdbscan'])['ambient_temperature'].agg(mean = 'mean')[-2:].sort_values(by = 'mean').index
        n = dict_turbine_x[key].groupby(['kmean'])['ambient_temperature'].agg(mean = 'mean').sort_values(by = 'mean').index
        
        if len(m) > 0 and len(n) > 0 and sum(m*n) == 0:
            dict_turbine_x[key]['kmean'] = 1 - dict_turbine_x[key]['kmean']
            
        dict_turbine_x[key]['hdbscan'] = np.where(dict_turbine_x[key]['hdbscan'] == -1, dict_turbine_x[key]['kmean'], dict_turbine_x[key]['hdbscan'])
    except:
        pass
    
# To have two OHE columns for both labels:

for key in dict_turbine_x.keys():
    if len(dict_turbine_x[key]) == 0:
        continue
    if 'kmean' in dict_turbine_x[key].columns:
        dict_turbine_x[key]['kmean_2'] = 1 - dict_turbine_x[key]['kmean']
    if 'hdbscan' in dict_turbine_x[key].columns:
        dict_turbine_x[key]['hdbscan_2'] = 1 - dict_turbine_x[key]['hdbscan']

# Correcting skewness of the features:

from sklearn.preprocessing import MinMaxScaler, RobustScaler, PowerTransformer, StandardScaler

dict_scaler_powertrans = {}

for key in dict_turbine_x.keys():
    if len(dict_turbine_x[key]) == 0:
        continue
    columns = list(dict_turbine_x[key].columns)[:-4]
    
    if len(columns) > 0:
        dict_scaler_powertrans[key] = PowerTransformer()
        dict_turbine_x[key][columns] = pd.DataFrame(dict_scaler_powertrans[key].fit_transform(dict_turbine_x[key][columns]), columns = columns, index = dict_turbine_x[key].index)
# Concatenating all into single df:

df = pd.DataFrame()
for key in dict_turbine_x.keys():
    if len(dict_turbine_x[key]) > 0:
        print(f"DEBUG: Adding {key} with {len(dict_turbine_x[key])} rows")
        dict_turbine_x[key]['turbine_id'] = key
        dict_turbine_x[key] = pd.concat([dict_turbine_x[key], dict_turbine_y[key]], axis = 1)
        df = pd.concat([df, dict_turbine_x[key]], axis = 0)
    else:
        print(f"DEBUG: Skipping {key} - empty")
print(f"DEBUG: After concatenation - df shape: {df.shape}")
# Check for null values:

print(f"DEBUG: Before dropna - df shape: {df.shape}")
print(df.isna().sum())

# Dropping null values:

df = df.dropna()
print(f"DEBUG: After dropna - df shape: {df.shape}")

# Visualize 'Target' column:

fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
df['Target'].plot(kind = 'hist', color = 'grey', bins = 50, ax=ax)
ax.set_title('Target Distribution')
plt.tight_layout()
plt.savefig('target_histogram.png', dpi=100, bbox_inches='tight')
plt.close()

df['Target'].skew()
len(df[(df['Target'] < 30) | (df['Target'] > 60)])
# Remove extreme values with less samples:

# df = df[(df['Target'] > 35) & (df['Target'] < 60)]
# Defining numerical columns for visualization:

num_columns = [column for column in df.columns if column != 'turbine_id']
print(f"DEBUG: Before features plot - df shape: {df.shape}, num_columns: {len(num_columns)}")
print(f"DEBUG: Columns list: {num_columns[:5]}...")  # Print first 5 columns
len(num_columns)
# Plot features wrt. target:

if len(df) > 0 and len(num_columns) > 0:
    fig, axes = plt.subplots(7, 5, figsize = (30, 30), dpi=80)
    axes = axes.flat

    for i, (ax, column) in enumerate(zip(axes, num_columns)):
        if column in df.columns and len(df[column].dropna()) > 0:
            ax.scatter(x = df[column], y = df['Target'], color = 'blue', alpha = 0.8, s=100, edgecolors='black', linewidth=0.5)
            ax.set_title(column, fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(num_columns), len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('features_vs_target_raw.png', dpi=80, bbox_inches='tight')
    plt.close()
    print(f"Saved features_vs_target_raw.png with {len(num_columns)} features and {len(df)} samples")
else:
    print(f"Warning: Not enough data for features plot. df size: {len(df)}, columns: {len(num_columns)}")

# Remove outliers from the above graphs:

print(len(df[df['ambient_temperature'] > 10]))
df = df[~(df['ambient_temperature'] > 10)]

# print(len(df[df['generator_winding_temp_max'] > 5]))
# df = df[~(df['generator_winding_temp_max'] > 5)]

# print(len(df[df['reactive_power'] > 10]))
# df = df[~(df['reactive_power'] > 10)]

# print(len(df[(df['nc1_inside_temp'] > 3.75) | (df['nc1_inside_temp'] < -6)]))
# df = df[~((df['nc1_inside_temp'] > 3.75) | (df['nc1_inside_temp'] < -6))]

print(len(df[(df['reactice_power_calculated_by_converter'] > 10) | (df['reactice_power_calculated_by_converter'] < -10)]))
df = df[~((df['reactice_power_calculated_by_converter'] > 10) | (df['reactice_power_calculated_by_converter'] < -10))]

print(len(df[df['reactive_power'] > 4]))
df = df[~(df['reactive_power'] > 4)]

# print(len(df[df['power_frm_wind_speed'] > 25]))
# df = df[~(df['power_frm_wind_speed'] > 25)]

# print(len(df[(df['wind_velocity'] > 4) | (df['wind_velocity'] < -4)]))
# df = df[~((df['wind_velocity'] > 4) | (df['wind_velocity'] < -4))]

# print(len(df[(df['diff_active_power'] > 35) | (df['diff_active_power'] < -35)]))
# df = df[~((df['diff_active_power'] > 35) | (df['diff_active_power'] < -35))]

print(len(df[(df['diff_reactive_power'] > 20) | (df['diff_reactive_power'] < -20)]))
df = df[~((df['diff_reactive_power'] > 20) | (df['diff_reactive_power'] < -20))]

print(len(df[(df['diff_nacelle_temp'] > 10) | (df['diff_nacelle_temp'] < -10)]))
df = df[~((df['diff_nacelle_temp'] > 10) | (df['diff_nacelle_temp'] < -10))]

# print(len(df[df['phase_angle'] < -5]))
# df = df[~(df['phase_angle'] < -5)]

# Save 'turbine_id' feature for stratified kfold train-test split:

turbine_id = df['turbine_id']
# One Hot Encode categorical 'turbine_id' feature: 

df = pd.get_dummies(df, columns = ['turbine_id'], prefix = 'cat__')

df.head()

# from pandas_profiling import ProfileReport

# profile = ProfileReport(df)

# profile.to_file(output_file = 'Profile_report.html')

# Plotting to visualize distribution of the features after skewness correction:

fig, axes = plt.subplots(7,5, figsize = (20, 10))

axes = axes.flat

for ax, column in zip(axes, num_columns):
    if column in df[num_columns].columns:
        df[column].plot(kind = 'hist', bins = 25, color = 'black', ax=ax)
        ax.set_title(column, fontsize=8)
        ax.axes.get_yaxis().set_visible(False)                                    #to remove y axis
    else:
        ax.axis('off')
        
plt.tight_layout()
plt.savefig('Skewness.png', dpi=80, bbox_inches='tight')
plt.close()
print(f"Saved Skewness.png with {len(num_columns)} feature histograms")
df.describe()
df_transformed = df.drop('Target', axis = 1)
list(df_transformed.columns)

transformed_num_columns = [column for column in list(df_transformed.columns) if column.split('__')[0] != 'cat']

# Save correlation heatmap NOW before any filtering
if len(transformed_num_columns) > 0 and len(df_transformed) > 0:
    # Calculate correlation
    corr_data = df_transformed[transformed_num_columns].corr()
    if not corr_data.empty and corr_data.notna().any().any():
        plt.figure(figsize = (25, 25), dpi=80)
        sns.heatmap(corr_data, cmap = 'RdYlGn', annot = True, annot_kws = {'fontsize': 8}, linewidths = 0.2, vmin=-1, vmax=1)
        plt.title('Feature Correlation Matrix', fontsize=16)
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=80, bbox_inches='tight')
        plt.close()
        print(f"Saved correlation_heatmap.png with {len(transformed_num_columns)} features and {len(df_transformed)} samples")
    else:
        print("Warning: Correlation data is empty or all NaN")
else:
    print(f"Warning: Not enough data for correlation heatmap. Columns: {len(transformed_num_columns)}, Samples: {len(df_transformed)}")

# Checking skewness of the columns:

df_transformed[transformed_num_columns].skew(axis = 0)

# # Correcting skewness of some columns by taking cbrt:

# import numpy as np

# # transformed_skewed_columns = transformed_num_columns

# for column in transformed_skewed_columns:
#     df_transformed[column] = np.cbrt(df_transformed[column])
#     print(column, '=> done')
# # Correcting skewness of some columns by boxcox transformation:

# from scipy import stats

# transformed_skewed_columns = transformed_num_columns

# list_lambda = []
# for column in transformed_skewed_columns:
#     m, n = stats.boxcox(1 + df_transformed[column])
#     print(column, '=> done')
    
#     df_transformed[column] = pd.Series(m, index = df_transformed.index)
#     list_lambda.append(n)
# # Checking skewness of the columns after transformation:

# df_transformed[transformed_num_columns].skew(axis = 0)
# # Visualization of skewness correction:

# transformed_num_columns = [column for column in list(df_transformed.columns) if column.split('__')[0] != 'cat']

# fig, axes = plt.subplots(6,6, figsize = (20, 8))

# axes = axes.flat

# for ax, column in zip(axes, transformed_num_columns):
#     df_transformed[column].plot(kind = 'hist', bins = 25, color = 'black', ax= ax)
#     ax.title.set_text(column)
#     ax.axes.get_yaxis().set_visible(False)              #to remove y axis
# plt.tight_layout()
# list_lambda
# Check null values after skewness correction:

df_transformed.isnull().sum()
# df['Target'].skew()
# from scipy import stats
# from scipy.special import inv_boxcox

# m, n = stats.boxcox(df['Target'])

# df['Target'] = pd.Series(m)
# target = inv_boxcox(df['Target'], n)
# df['Target'].skew()
plt.figure(figsize=(10, 6), dpi=100)
df['Target'].plot(kind = 'box', ax=plt.gca())
plt.title('Target Distribution Box Plot')
plt.tight_layout()
plt.savefig('target_distribution_box.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved target_distribution_box.png")

# , alpha = 0.5, bins = 50
# To check correlation btw. columns:
# (Heatmap now created earlier after df_transformed creation)

# num_columns = [column for column in list(df_transformed.columns) if column.split('__')[0] != 'cat']

# import matplotlib.pyplot as plt
# import seaborn as sns

# if len(num_columns) > 0 and len(df_transformed) > 0:
#     # Calculate correlation
#     corr_data = df_transformed[num_columns].corr()
#     if not corr_data.empty and corr_data.notna().any().any():
#         plt.figure(figsize = (25, 25), dpi=80)
#         sns.heatmap(corr_data, cmap = 'RdYlGn', annot = True, annot_kws = {'fontsize': 8}, linewidths = 0.2, vmin=-1, vmax=1)
#         plt.title('Feature Correlation Matrix', fontsize=16)
#         plt.tight_layout()
#         plt.savefig('correlation_heatmap.png', dpi=80, bbox_inches='tight')
#         plt.close()
#         print(f"Saved correlation_heatmap.png with {len(num_columns)} features")
#     else:
#         print("Warning: Correlation data is empty or all NaN")
# else:
#     print(f"Warning: Not enough data for correlation heatmap. Columns: {len(num_columns)}, Samples: {len(df_transformed)}")
# Print column and index:

for i, column in zip(range(0, len(df_transformed)), num_columns):
    print(column, ' ======> ', i)

# Remove columns which are not necessary:

remove_index = [0, 8, 13, 14, 16, 17, 18, 19, 20, 22, 23]

selected_columns = [element for i, element in enumerate(list(df_transformed.columns)) if i not in remove_index]
selected_columns

# 0, 8, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 35
df_selected = df_transformed[selected_columns]
# Check correlation after feature selection:

num_columns2 = [column for column in list(df_selected.columns) if column.split('__')[0] != 'cat']

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize = (20, 15))
sns.heatmap(df_selected[num_columns2].corr(), cmap = 'RdYlGn', annot = True, annot_kws = {'fontsize': 10}, linewidths = 0.2)
x = df_selected
y = df['Target']
(df_selected.index != turbine_id.index).sum()
# Stratified kfold split of data into train-test
# Ensure proportional split of data based on turbine groups:

# from sklearn.model_selection import StratifiedKFold

# kfold = StratifiedKFold(n_splits = 6, shuffle = True)

# for train_index, test_index in kfold.split(df_selected, turbine_id):
#     x_train, x_test = x.iloc[train_index], x.iloc[test_index]
#     y_train, y_test = y.iloc[train_index], y.iloc[test_index]
# print(x_train.shape[0], x_test.shape[0])
# from sklearn.linear_model import LinearRegression

# lr = LinearRegression() 
# lr.fit(x_train, y_train)
# from xgboost import XGBRegressor

# xgb = XGBRegressor() 
# xgb.fit(x_train, y_train)
# from lightgbm import LGBMRegressor

# lgb = LGBMRegressor() 
# lgb.fit(x_train, y_train)
# from sklearn.ensemble import HistGradientBoostingRegressor

# hgb = HistGradientBoostingRegressor() 
# hgb.fit(x_train, y_train)
# from sklearn.svm import SVR

# svr = SVR(kernel = 'rbf', C = 1000000, epsilon = 0.001)

# svr.fit(x_train, y_train)
# from sklearn.metrics import mean_absolute_percentage_error, r2_score

# def evaluation(model):
#     train_pred = model.predict(x_train)
#     test_pred = model.predict(x_test)

#     mape_test = mean_absolute_percentage_error(y_test, test_pred)
#     mape_train = mean_absolute_percentage_error(y_train, train_pred)
#     r2_test = r2_score(y_test, test_pred)
#     r2_train = r2_score(y_test, test_pred)

#     print("mape_test: {}, mape_train: {}, r2_test: {}, r2_train: {}".format(mape_test, mape_train, r2_test, r2_train))
# evaluation(lr)
# evaluation(xgb)
# evaluation(lgb)
# evaluation(hgb)
import tensorflow.keras as tf
from tensorflow.keras.layers import LeakyReLU
model = tf.models.Sequential()

model.add(tf.layers.Dense(3072, activation = LeakyReLU(alpha=0.1), input_shape = (x.shape[1],), kernel_initializer='HeNormal'))
model.add(tf.layers.Dropout(0.2))

model.add(tf.layers.Dense(2048, activation = 'selu', kernel_initializer='LecunNormal'))
model.add(tf.layers.BatchNormalization(momentum = 0.99, epsilon = 0.001))
model.add(tf.layers.Dropout(0.2))
model.add(tf.layers.Dense(2048, activation = 'selu', kernel_initializer='LecunNormal'))
model.add(tf.layers.BatchNormalization(momentum = 0.99, epsilon = 0.001))
model.add(tf.layers.Dropout(0.2))
model.add(tf.layers.Dense(2048, activation = 'selu', kernel_initializer='LecunNormal'))
model.add(tf.layers.BatchNormalization(momentum = 0.99, epsilon = 0.001))
model.add(tf.layers.Dropout(0.2))
model.add(tf.layers.Dense(256, activation = 'selu', kernel_initializer='LecunNormal'))

model.add(tf.layers.Dense(1, activation = 'linear'))
data_size = x.shape[0]
epochs = 1000
batch_size = 600

steps = int((data_size/batch_size)*epochs)
steps = max(steps, 1)  # Ensure at least 1 step

def decayed_learning_rate(step):
    decay_steps = max(steps/800, 1)  # Avoid division by zero
    initial_learning_rate = 5E-3
    decay_rate = 0.99
    return initial_learning_rate * decay_rate ** (step / decay_steps)

lst = []
for i in range(int(steps)):
    lst.append(decayed_learning_rate(i))
    
# Save learning rate schedule plot
if len(lst) > 0:
    plt.figure(figsize=(12, 5), dpi=100)
    plt.plot(lst, linewidth=2)
    plt.axhline(y = 1E-3, color = 'r', linestyle = '-', label='Min LR')
    plt.xlabel('Step')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('learning_rate_schedule.png', dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved learning_rate_schedule.png")
    lst[-1]

from tensorflow.keras.optimizers import RMSprop, Adam, SGD

# optimizer = SGD(learning_rate = 1E-3) 

# optimizer = Adam(2E-3)

initial_learning_rate = 5E-3
lr_schedule = tf.optimizers.schedules.ExponentialDecay(initial_learning_rate,
                                                        decay_steps = max(int(steps/800), 1),
                                                        decay_rate = 0.99,
                                                        staircase = False,
                                                      )

optimizer = Adam(learning_rate = lr_schedule)

model.compile(loss = 'MeanAbsolutePercentageError', optimizer = optimizer)

# MeanSquaredError, MeanAbsoluteError, MeanAbsolutePercentageError, MeanSquaredLogarithmicError
# , metrics = 'mean_absolute_percentage_error'
# , momentum = 0.5, nesterov = False
model.summary()

# Check if there's enough data to train
if len(x) > 0 and len(y) > 0:
    history = model.fit(x, y,
    #                     validation_data = (x_test, y_test),
    #                     validation_split = 0.2,
                        epochs = 1000,
                        batch_size = min(600, len(x)),
                        verbose = 1)
else:
    print("Warning: Not enough data to train the model. Skipping training.")
    history = None
import matplotlib.pyplot as plt

if history is not None and len(history.history) > 0:
    fig, ax = plt.subplots(1, 1, figsize = (12, 6), dpi=100)

    if 'loss' in history.history and len(history.history['loss']) > 0:
        ax.plot(history.history['loss'], linewidth=2, label='Training Loss')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss (MAPE)', fontsize=12)
        ax.set_title('Model Training Loss', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
        plt.close()
        print("Saved training_history.png")
    else:
        print("Warning: No loss data in history")
else:
    print("Skipping training history plot - no training performed")

# from sklearn.metrics import mean_absolute_percentage_error, r2_score

# test_pred = model.predict(x_test)
# mean_absolute_percentage_error(y_test, test_pred)
# Save training history

import pickle

if history is not None:
    with open('./train_history_dict', 'wb') as file_pi:
        pickle.dump(history.history, file_pi)

# Save model

model_json = model.to_json()
with open("model.json", "w") as json_file:
    json_file.write(model_json)

model.save_weights("model.weights.h5")
print("Saved model to disk")
from tensorflow.keras.models import model_from_json
try:
    json_file = open('../input/renew-power-hackathon-model/model.json', 'r')           # Provide the model.json file directory
    loaded_model_json = json_file.read()
    json_file.close()

    loaded_model = model_from_json(loaded_model_json)

    loaded_model.load_weights("../input/renew-power-hackathon-model/model.weights.h5")        # Provide the model.weights.h5 file directory
    print("Loaded model from disk")
    loaded_model.summary()
except:
    print("Could not load model from specified directory. Using current model instead.")
    loaded_model = model
# from sklearn.metrics import mean_absolute_percentage_error, r2_score

# test_pred = loaded_model.predict(x_test)
# mean_absolute_percentage_error(y_test, test_pred)
df_test = pd.read_csv("data/test.csv")                  # Provide the test.csv file directory

df_test.head()
df_test.shape

# Converting temp from C to K:

# df_test['ambient_temperature'] = df_test['ambient_temperature'] + 273
# df_test['nc1_inside_temp'] = df_test['nc1_inside_temp'] + 273
# df_test['nacelle_temp'] = df_test['nacelle_temp'] + 273

# Powers:

df_test['apparent_power'] = (df_test['active_power_raw']**2 + df_test['reactive_power']**2)**0.5
# df_test['power_factor'] = df_test['active_power_raw']/df_test['apparent_power']

df_test['apparent_power_by_converter'] = (df_test['active_power_calculated_by_converter']**2 + df_test['reactice_power_calculated_by_converter']**2)**0.5
# df_test['power_factor_by_converter'] = df_test['active_power_calculated_by_converter']/df_test['apparent_power_by_converter']

df_test['power_diff'] =  df_test['grid_power10min_average'] - df_test['apparent_power_by_converter']

# df_test['power_sum'] = df_test['active_power_raw'] + df_test['reactive_power']
# df_test['power_sum_by_converter'] = df_test['active_power_calculated_by_converter'] + df_test['reactice_power_calculated_by_converter']

df_test['power_frm_wind_speed'] = (df_test['wind_speed_raw']**3)/df_test['ambient_temperature']                       #Generate power directly proportional to v**3

# Wind speed:

df_test['wind_speed_frm_raw_power'] = (df_test['ambient_temperature'] * df_test['active_power_raw'])**(1/3)
df_test['wind_speed_frm_apparent_power'] = (df_test['ambient_temperature'] * df_test['apparent_power'])**(1/3)
df_test['wind_speed_frm_avg_power'] = (df_test['ambient_temperature'] * df_test['grid_power10min_average'])**(1/3)

# df_test['wind_speed_frm_power_sum'] = (df_test['ambient_temperature'] * df_test['power_sum'])**(1/3)
# df_test['wind_speed_frm_power_sum_by_converter'] = (df_test['ambient_temperature'] * df_test['power_sum_by_converter'])**(1/3)

import numpy as np

df_test['cos_wind_direction'] = np.cos(np.radians(df_test['wind_direction_raw']))
df_test['wind_velocity'] = df_test['wind_speed_raw'] * df_test['cos_wind_direction']

df_test['resultant_wind_speed'] = (df_test['wind_speed_raw']**2 + df_test['wind_speed_turbulence']**2)**0.5
df_test['resultant_wind_velocity'] = df_test['resultant_wind_speed'] * df_test['cos_wind_direction']

df_test['frictional_factor'] = df_test['generator_speed']**2                                                         #Frictional force directly proportional to omega**2

df_test['diff_active_power'] = df_test['active_power_raw'] - df_test['active_power_calculated_by_converter']         #Difference btw. input & output of convertor
df_test['diff_reactive_power'] = df_test['reactive_power'] - df_test['reactice_power_calculated_by_converter']       #Difference btw. input & output of convertor
df_test['diff_nacelle_temp'] = df_test['nc1_inside_temp'] - df_test['nacelle_temp']                                  #Difference between inside and outside nacelle temp

# Phase angle between active and reactive power:

df_test['phase_angle'] = np.arctan(df_test['reactive_power']/df_test['active_power_raw'])
# df_test['phase_angle_by_converter'] = np.arctan(df_test['reactice_power_calculated_by_converter']/df_test['active_power_calculated_by_converter'])
dict_turbine_x_test = {}

for turbine_id, data in df_test.groupby('turbine_id'):
    
    data = data.drop(['turbine_id'], axis =1)
    dict_turbine_x_test[turbine_id] = data
# All turbine's name as keys:

dict_turbine_x_test.keys()
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
# from cuml.manifold import TSNE
from sklearn.cluster import KMeans
from hdbscan import flat
from hdbscan.flat import (HDBSCAN_flat,
                          approximate_predict_flat,
                          membership_vector_flat,
                          all_points_membership_vectors_flat)
import matplotlib.pyplot as plt

dict_scaler_minmax2 = {}

for key in dict_turbine_x_test.keys():
    
#     Select features to be used for clustering:
    df2 = dict_turbine_x_test[key]
    df2 = df2[['ambient_temperature', 'wind_direction_raw', 'wind_speed_turbulence', 'wind_speed_raw']]
    
#     Scaling before clustering:
    dict_scaler_minmax2[key] = MinMaxScaler()
    df2 = pd.DataFrame(dict_scaler_minmax2[key].fit_transform(df2), columns = df2.columns, index = df2.index)
    
#     KMean clusttering:
    if key in dict_kmean:
        pred_km = dict_kmean[key].predict(df2)
    else:
        print(f'Skipping KMean prediction for {key} - model not trained')
        pred_km = np.zeros(len(df2), dtype=int)
    
#     HBDSCAN clusterring:
    if key in dict_hbds:
        try:
            labels, proba = approximate_predict_flat(dict_hbds[key], df2, n_clusters = 2)
            pred_hbds = labels
        except:
            print('HDBSCAN failed for -->', key)
    #         If HDBSCAN fails to form two clusters then use Kmean
            pred_hbds = pred_km
    else:
        print(f'Using KMean for {key} - HDBSCAN model not trained')
        pred_hbds = pred_km
    
#     Save labels
    dict_turbine_x_test[key]['hdbscan'] = pred_hbds
    dict_turbine_x_test[key]['kmean'] = pred_km
    
# #     Uncomment below to visualize clusttering:
    
# #     t-SNE plot:
#     tsne = TSNE(random_state = 6, 
#                 n_components = 2, perplexity = 30, 
#                 early_exaggeration = 25, late_exaggeration = 15, 
#                 learning_rate = 50, n_iter = 2000, 
#                 method = 'barnes_hut', exaggeration_iter = 250)
#     df_tsne = tsne.fit_transform(df2)
    
# #     Plotting Clusttering results:
#     fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize = (20, 5))
#     fig.suptitle(key)
    
#     ax1.scatter(df_tsne[:,0], df_tsne[:,1], s = 0.5, label = 't-SNE')
#     ax2.scatter(df_tsne[:,0], df_tsne[:,1], c = pred_km, s = 0.5, label = 'Kmean')
#     ax3.scatter(df_tsne[:,0], df_tsne[:,1], c = pred_hbds, s = 0.5, label = 'HBDSCAN')
    
#     ax1.legend()
#     ax2.legend()
#     ax3.legend()
    
#     plt.show()
# To set label 1 for hot season and label 0 for other seasons: 

for key in dict_turbine_x_test.keys():
    if len(dict_turbine_x_test[key]) == 0 or 'hdbscan' not in dict_turbine_x_test[key].columns:
        continue
    try:
        idx = dict_turbine_x_test[key].groupby(['hdbscan'])['ambient_temperature'].agg(mean = 'mean')[-2:].sort_values(by = 'mean').index
        if len(idx) > 0 and idx[0] == 1:
            dict_turbine_x_test[key]['hdbscan'] = np.where(dict_turbine_x_test[key]['hdbscan'] == -1, dict_turbine_x_test[key]['hdbscan'], 1 - dict_turbine_x_test[key]['hdbscan'])
    except:
        pass

# To impute the noise labels (-1) in hdbscan with kmean labels: 

for key in dict_turbine_x_test.keys():
    if len(dict_turbine_x_test[key]) == 0 or 'hdbscan' not in dict_turbine_x_test[key].columns:
        continue
    try:
        m = dict_turbine_x_test[key].groupby(['hdbscan'])['ambient_temperature'].agg(mean = 'mean')[-2:].sort_values(by = 'mean').index
        n = dict_turbine_x_test[key].groupby(['kmean'])['ambient_temperature'].agg(mean = 'mean').sort_values(by = 'mean').index
        
        if len(m) > 0 and len(n) > 0 and sum(m*n) == 0:
            dict_turbine_x_test[key]['kmean'] = 1 - dict_turbine_x_test[key]['kmean']
            
        dict_turbine_x_test[key]['hdbscan'] = np.where(dict_turbine_x_test[key]['hdbscan'] == -1, dict_turbine_x_test[key]['kmean'], dict_turbine_x_test[key]['hdbscan'])
    except:
        pass

# To have two OHE columns for both labels:

for key in dict_turbine_x_test.keys():
    if len(dict_turbine_x_test[key]) == 0:
        continue
    if 'kmean' in dict_turbine_x_test[key].columns:
        dict_turbine_x_test[key]['kmean_2'] = 1 - dict_turbine_x_test[key]['kmean']
    if 'hdbscan' in dict_turbine_x_test[key].columns:
        dict_turbine_x_test[key]['hdbscan_2'] = 1 - dict_turbine_x_test[key]['hdbscan']
# Seperate scaling each turbine with scaler from train df:

for key in dict_turbine_x_test.keys():
    if len(dict_turbine_x_test[key]) == 0 or key not in dict_scaler_powertrans:
        continue
    columns = list(dict_turbine_x_test[key].columns)[:-4]
    if len(columns) > 0:
        dict_turbine_x_test[key][columns] = pd.DataFrame(dict_scaler_powertrans[key].transform(dict_turbine_x_test[key][columns]), columns = columns, index = dict_turbine_x_test[key][columns].index)
# Concatenating all into single df:

df_test = pd.DataFrame()
for key in dict_turbine_x_test.keys():
    dict_turbine_x_test[key]['turbine_id'] = key
    df_test = pd.concat([df_test, dict_turbine_x_test[key]], axis = 0)
# One Hot Encode categorical 'turbine_id' feature:

df_test = pd.get_dummies(df_test, columns = ['turbine_id'], prefix = 'cat__')

df_test.head()
# Print column and index:

num_columns = [column for column in list(df_test.columns) if column.split('__')[0] != 'cat']

for i, column in zip(range(0, len(df_test)), num_columns):
    print(column, ' ======> ', i)


# Remove columns which are not necessary (present in train df):

remove_index = [0, 8, 13, 14, 16, 17, 18, 19, 20, 22, 23]

selected_columns = [element for i, element in enumerate(list(df_transformed.columns)) if i not in remove_index]
selected_columns

# 0, 1, 8, 9, 10, 15, 16, 18, 19, 21, 22, 23, 24, 25, 27, 28, 29, 33
# Only select columns that exist in df_test
available_columns = [col for col in selected_columns if col in df_test.columns]
df_selected = df_test[available_columns]
# Check for null values:

df_selected.isna().sum()
df_selected = df_selected.sort_index()

df_selected.head()
# Prediction:

try:
    df_test_pred = loaded_model.predict(df_selected)
    df_test_pred = pd.DataFrame(df_test_pred)
    df_test_pred.columns = ['Target']
    df_test_pred[df_test_pred['Target'] < 0] = df_test_pred['Target'].mean()

    df_test_pred.to_csv("Submission.csv", index = False)
    df_test_pred.head()
    # df_test_pred.plot(kind = 'box')
    df_test_pred.skew()
    df_test_pred.isna().sum()

    df_test_pred.shape
    print("Predictions saved to Submission.csv successfully!")
except Exception as e:
    print(f"Error during prediction: {e}")
    print("Creating empty submission file...")
    pd.DataFrame({'Target': []}).to_csv("Submission.csv", index=False)