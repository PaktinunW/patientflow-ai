import pandas as pd

#Load the original dataset
df = pd.read_csv("KaggleV2-May-2016.csv.zip", dtype={"PatientId": "string", "AppointmentID": "string"})

print("Original dataset shape:", df.shape)

#Remove invalid ages (negative values)
df = df[df['Age'] >= 0].copy()

#Convert date columns to datetime
df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])

#Remove invalid appointment dates
df = df[df['AppointmentDay'].dt.normalize() >= df['ScheduledDay'].dt.normalize()].copy()

#Display the cleaned dataset dimensions
print("Cleaned dataset shape:", df.shape)

# Feature Engineering

# Calculate appointment waiting time
df["WaitingDays"] = (
    df["AppointmentDay"].dt.normalize()
    - df["ScheduledDay"].dt.normalize()
).dt.days

# Extract appointment weekday
df["AppointmentWeekday"] = (
    df["AppointmentDay"].dt.day_name()
)

# Extract appointment month
df["AppointmentMonth"] = (
    df["AppointmentDay"].dt.month
)

# Convert target variable into numerical values
df["NoShow"] = df["No-show"].map({
    "Yes": 1,
    "No": 0
})

# Display new features
print("\nNew features:")
print(df[[
    "WaitingDays",
    "AppointmentWeekday",
    "AppointmentMonth",
    "NoShow"
]].head())

print("\nUpdated dataset shape:", df.shape)

# Validate new features
print("\nWaiting days statistics:")
print(df["WaitingDays"].describe())

print("\nNegative waiting days:")
print((df["WaitingDays"] < 0).sum())

print("\nTarget variable distribution:")
print(df["NoShow"].value_counts())

print("\nMissing values in new features:")
print(df[[
    "WaitingDays",
    "AppointmentWeekday",
    "AppointmentMonth",
    "NoShow"
]].isnull().sum())

# Save the processed dataset
df.to_csv("patient_appointments_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully.")
