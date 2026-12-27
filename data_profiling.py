import pandas as pd

# Load the dataset
df = pd.read_csv("KaggleV2-May-2016.csv.zip", dtype={"PatientId": "string", "AppointmentID": "string"})

#Display the first five rows
print(df.head())

#Display the dataset dimensions
print("Dataset shape:", df.shape)

#Display column names
print("\nColumn names:")
print(df.columns.tolist())

#Display data types
print("\nData types:")
print(df.dtypes)

#Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

#Check for duplicate recrds
print("\nDuplicate records:")
print(df.duplicated().sum())

#Display descriptive statistics
print("\nDescriptive statistics:")
print(df.describe())

#Analyze appointment attendance
print("\nAppointment attendance:")
print(df['No-show'].value_counts())

#Calculate no-show rate
no_show_rate = (df['No-show'] == 'Yes').mean() * 100

print(f"\nNo-show rate: {no_show_rate:.2f}%")

#Data Quality Validation
#Check invalid ages
print("\nInvalid ages:")
print(df[df['Age'] < 0])

#Check duplicate AppointmentIDs
print("\nDuplicate AppointmentIDs:")
print(df['AppointmentID'].duplicated().sum())

#Check disability category values
print("\nHandcap values:")
print(df['Handcap'].value_counts().sort_index())

#convert date columns for validation
scheduled = pd.to_datetime(df['ScheduledDay'])
appointment = pd.to_datetime(df['AppointmentDay'])

#Check invalid appointment dates
print("\nAppointment before scheduled dates:")
print((appointment.dt.normalize() < scheduled.dt.normalize()).sum())
