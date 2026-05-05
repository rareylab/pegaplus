import numpy as np

def read_csv(fileField):
    counter = 0
    with open(fileField.path, 'r') as file_handle:
      for line in file_handle:
        counter += 1

    matrix = np.zeros((counter, counter))
    currentRow = 0
    with open(fileField.path, 'r') as file_handle:
      for line in file_handle:
        values = line.split(",")
        for index, value in enumerate(values):
          matrix[currentRow][index] = value
        currentRow += 1

    return matrix