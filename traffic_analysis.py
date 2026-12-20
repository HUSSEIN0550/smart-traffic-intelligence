import pandas as pd
import matplotlib.pyplot as plt

# Load traffic data
df = pd.read_csv("traffic_data.csv")

# Display the first five rows
print(df.head())
print("\nDataset shape:", df.shape)
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])
# Check missing values
print("\nMissing values:")
print(df.isnull().sum())
# Check data types
print("\nData types:")
print(df.dtypes)
# Descriptive statistics
print("\nDescriptive Statistics:")
print(df.describe())
# Extract final traffic statistics
final_data = df.iloc[-1]

print("\n========== FINAL TRAFFIC SUMMARY ==========")

print("Video Duration:", final_data["Time"], "seconds")
print("Total Vehicles:", final_data["Total Vehicles"])
print("Cars:", final_data["Cars"])
print("Trucks:", final_data["Trucks"])
print("Buses:", final_data["Buses"])
print("Motorcycles:", final_data["Motorcycles"])
print("Traffic Flow:", final_data["Traffic Flow"], "veh/min")

print("===========================================")
# Congestion distribution
congestion_distribution = (
    df["Congestion Level"].value_counts(normalize=True) * 100
)

print("\nCongestion Distribution (%):")
print(congestion_distribution.round(2))
# Speed analysis
print("\n========== SPEED ANALYSIS ==========")

print(f"Average Speed: {df['Average Speed'].mean():.2f} px/s")
print(f"Minimum Speed: {df['Average Speed'].min():.2f} px/s")
print(f"Maximum Speed: {df['Average Speed'].max():.2f} px/s")
print(f"Median Speed: {df['Average Speed'].median():.2f} px/s")

print("====================================")
# Vehicle density analysis
print("\n========== VEHICLE DENSITY ==========")

print(f"Average Vehicles: {df['Current Vehicles'].mean():.2f}")
print(f"Minimum Vehicles: {df['Current Vehicles'].min()}")
print(f"Maximum Vehicles: {df['Current Vehicles'].max()}")
print(f"Median Vehicles: {df['Current Vehicles'].median():.2f}")

print("=====================================")
# Vehicle type distribution chart
labels = ["Cars", "Trucks", "Buses", "Motorcycles"]

values = [
    final_data["Cars"],
    final_data["Trucks"],
    final_data["Buses"],
    final_data["Motorcycles"]
]

plt.figure(figsize=(8, 6))
plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
plt.title("Vehicle Type Distribution")
plt.savefig("outputs/vehicle_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
# Congestion distribution chart
plt.figure(figsize=(8, 6))

plt.pie(
    congestion_distribution.values,
    labels=congestion_distribution.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Traffic Congestion Distribution")
plt.savefig("outputs/congestion_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
# Vehicle count over time
plt.figure(figsize=(10, 5))

plt.plot(
    df["Time"],
    df["Current Vehicles"],
    color="blue",
    linewidth=1.5
)

plt.title("Vehicle Count Over Time")
plt.xlabel("Time (seconds)")
plt.ylabel("Number of Vehicles")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/vehicle_count_over_time.png", dpi=300, bbox_inches="tight")
plt.show()
# Average speed over time
plt.figure(figsize=(10, 5))

plt.plot(
    df["Time"],
    df["Average Speed"],
    color="orange",
    linewidth=1.5
)

plt.title("Average Vehicle Speed Over Time")
plt.xlabel("Time (seconds)")
plt.ylabel("Average Speed (px/s)")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/average_speed_over_time.png", dpi=300, bbox_inches="tight")
plt.show()
# Traffic flow over time
plt.figure(figsize=(10, 5))

plt.plot(
    df["Time"],
    df["Traffic Flow"],
    color="green",
    linewidth=1.5
)

plt.title("Traffic Flow Over Time")
plt.xlabel("Time (seconds)")
plt.ylabel("Traffic Flow (vehicles/min)")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/traffic_flow_over_time.png", dpi=300, bbox_inches="tight")
plt.show()