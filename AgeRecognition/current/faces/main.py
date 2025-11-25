import cv2
import os
import pandas as pd
from deepface import DeepFace

# Define the correct path to the faces directory
faces_directory = "C:/Users/CamTK/OneDrive/Documents/AgeRecognition/current/faces"

# Initialize data dictionary
data = {
    "Name": [],
    "Age": [],
    "Gender": [],
    "Race": [],
}

# Iterate through each image file in the directory
for file in os.listdir(faces_directory):
    file_path = os.path.join(faces_directory, file)  # Correct file path

    # Read image
    img = cv2.imread(file_path)

    if img is None:
        print(f"Error: Unable to load image {file}")
        continue  # Skip this file if it's not a valid image

    # Perform analysis
    result = DeepFace.analyze(img, actions=["age", "gender", "race"])

    # Extract results and append to the dictionary
    data["Name"].append(file.split(".")[0])  # Extract filename without extension
    data["Age"].append(result[0]["age"])
    data["Gender"].append(result[0]["dominant_gender"])
    data["Race"].append(result[0]["dominant_race"])

# Convert data into a DataFrame
df = pd.DataFrame(data)

# Display the DataFrame
print(df)

# Save the DataFrame to a CSV file
df.to_csv("people.csv", index=False)
