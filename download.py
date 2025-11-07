import kagglehub

# Download latest version
path = kagglehub.dataset_download("vigneshwar472/ucaucf-crime-annotation-dataset")

print("Path to dataset files:", path)