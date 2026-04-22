import os
import cv2
import numpy as np

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt 



# 50 x 50 pixels
img_size = 50


# locations of image files
ben_training_folder = "../archive/melanoma_cancer_dataset/train/benign/" 
mal_training_folder = "../archive/melanoma_cancer_dataset/train/malignant/" 

ben_testing_folder = "../archive/melanoma_cancer_dataset/test/benign/" 
mal_testing_folder = "../archive/melanoma_cancer_dataset/test/malignant/" 


ben_training_data = []
mal_training_data = []


ben_testing_data = []
mal_testing_data = []

# one-hot vectors
# [1,0] = benign
# [0, 1] = melanoma

for filename in os.listdir(ben_training_folder):
    
    try:
        path = ben_training_folder+filename
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))

        ben_training_data.append([np.array(img), np.array([1,0])])
    except:
        pass


for filename in os.listdir(mal_training_folder):
    
    try:
        path = mal_training_folder+filename
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))

        mal_training_data.append([np.array(img), np.array([0,1])])
    except:
        pass



for filename in os.listdir(ben_testing_folder):
    
    try:
        path = ben_testing_folder+filename
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))

        ben_testing_data.append([np.array(img), np.array([1,0])])
    except:
        pass


for filename in os.listdir(mal_testing_folder):
    
    try:
        path = mal_testing_folder+filename
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))

        mal_testing_data.append([np.array(img), np.array([0,1])])
    except:
        pass


ben_training_data = ben_training_data[0: len(mal_training_data)]

print("---------")
print(f"Benign training count: {len(ben_training_data)}")
print(f"Malignant training count: {len(mal_training_data)}")
print()
print(f"Benign testing count: {len(ben_testing_data)}")
print(f"Malignant testing count: {len(mal_testing_data)}")
print("---------")

training_data = ben_training_data + mal_training_data
np.random.shuffle(training_data)

np.save("melanoma_training_data.npy", np.array(training_data, dtype=object))

testing_data = ben_testing_data + mal_testing_data
np.random.shuffle(testing_data)

np.save("melanoma_testing_data.npy", np.array(testing_data, dtype=object))
