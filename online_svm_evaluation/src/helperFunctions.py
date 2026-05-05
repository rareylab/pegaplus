import re

def read_classes(file_handle):
    classSet = set()
    classes = []
    for line in file_handle:
      line = re.sub(r'[^a-zA-Z0-9]', '', line)
      if(line.isnumeric()):
        classSet.add(line)
        classes.append(int(line))
    return [classes, len(classSet)]