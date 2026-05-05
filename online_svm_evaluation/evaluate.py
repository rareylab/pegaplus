from src.molecule_io import count_entries_sdf, read_sdf
from src.helperFunctions import read_classes
from src.constants import FINGERPRINT_BITS
from src.clustering import kmeans_plusplus
from src.learnstuff import get_best_class, getClusterAssignment, learnPegasos, apply_learned_pegasos_model
from sklearn.metrics import adjusted_rand_score
from sklearn.utils import shuffle
from rdkit.Chem import AllChem
from rdkit import DataStructs
import copy
from pathlib import Path
import random
import argparse
import os
import numpy as np
import time

# morgan fingerprint 2,4 etc
fingerprintType = 4

test_files_path = Path('test_files')

parser = argparse.ArgumentParser(description="evaluation script for human in the loop process",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("-l", "--learning_method", required = True, choices=['pegasos', 'modifiedPegasos'], help="learning method")
parser.add_argument("-v", "--verbose", action="store_true", help="increase verbosity")
parser.add_argument("-i", "--input", required = True, help="input molecule file")
parser.add_argument("-c", "--classes", required = True, help="classes input file")
parser.add_argument("-s", "--strategy", required = True, choices=['0', '1', '2'], help="strategy to learn classes")
parser.add_argument("-o", "--output", help="ToDo impl ouput location")
parser.add_argument("-d", "--descriptor", required = True,choices=['fingerprint'], help="descriptors to use")
parser.add_argument("--iterations", type=int, help="number of iterations for this experiment")

args = parser.parse_args()
config = vars(args)
isFingerprint = False
learning_more_than_once_is_allowed = True
feature_name_list = []
calculator = None
iterations = 50
learning_method = "pegasos"
ari_cut_off = 0.95
learnstrategy = 0
p_lambda = 2
descriptor = ""
output = "./results/"

if args.iterations != None:
    iterations = args.iterations

if args.strategy != None:
    learnstrategy = args.strategy

if args.learning_method != None:
    learning_method = args.learning_method

if(args.descriptor == 'fingerprint'):
    isFingerprint = True
    descriptor=f"MorganFingerprint{fingerprintType}"

valid_mols_counter = 0
nof_mols = 0


X = None
y = None

if not os.path.isfile(args.input):
    print("Error: ", args.input, "does not exists")
    exit(-1)

if not os.path.isfile(args.classes):
    print("Error: ", args.classes, "does not exists")
    exit(-1)

with open(args.input, 'r') as file:
    nof_mols = count_entries_sdf(file)

with open(args.classes, 'r') as file:
    correct_classes, nof_classes = read_classes(file)

if not len(correct_classes) == nof_mols:
    print("Error: len(classes): ", len(correct_classes), " is not equal to len(molecules): ", nof_mols)
    exit(-1)

X = np.empty((nof_mols, FINGERPRINT_BITS), dtype=np.float32)

with open(args.input, 'rb') as file:
    for mol in read_sdf(file):
        if isFingerprint == True:
            # add fingerprint bits to the FP feature matrix
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, int(fingerprintType), FINGERPRINT_BITS)
            DataStructs.ConvertToNumpyArray(fp, X[valid_mols_counter, :])
        valid_mols_counter += 1

X = X[:valid_mols_counter]

num_of_man = []
num_of_ml = []
num_of_normal_svm_steps = []
num_of_modified_svm_steps = []

for ind in range(iterations):
    time_machine_learning = []
    clustering_result = kmeans_plusplus(X, nof_classes,ind)
    clusterAssignment = getClusterAssignment(clustering_result, correct_classes)
    classSet = set()

    for index, label in enumerate(clustering_result):
        clustering_result[index] = clusterAssignment.get(label)
        classSet.add(clustering_result[index])

    counter = 0
    clustering_result_manual = copy.deepcopy(clustering_result)
    manual_ari = []
    manual_ari_counter = []
    #initial value
    ari = adjusted_rand_score(clustering_result_manual, correct_classes)
    manual_ari.append(ari)
    manual_ari_counter.append(counter)


    #manual reassignment
    for index, label in enumerate(clustering_result_manual):
        if(ari > ari_cut_off):
            break
        if label != correct_classes[index]:
            clustering_result_manual[index] = correct_classes[index]
            counter = counter + 1
            ari = adjusted_rand_score(clustering_result_manual, correct_classes)
            manual_ari.append(ari)
            manual_ari_counter.append(counter)
    num_of_man.append(counter)

    # machine learning
    # initial learning
    # TIME BEGINS HERE
    start_time = time.perf_counter()
    modelDict = {}
    for classVal in classSet:
        modelDict[classVal] = learnPegasos(X,clustering_result,classVal,p_lambda)

    best_class_map = {}
    for classVal, model in modelDict.items():
        get_best_class(X, classVal, model, best_class_map)

    apply_learned_pegasos_model(clustering_result, best_class_map)
    end_time = time.perf_counter()
    time_machine_learning.append(end_time - start_time)

    #relearn step
    constraints = {}
    ml_ari_counter = []
    multipleLearnedValues = []
    ml_ari = []
    no_wrong_assigned_index_found = False
    assignments = 0
    already_visited = {}

    #initial value
    ari = adjusted_rand_score(clustering_result, correct_classes)
    ml_ari_counter.append(0)
    ml_ari.append(ari)
    last_index = 0

    counter_num_of_normal_svm_steps_in_iteration = 0
    counter_num_of_modified_svm_steps_in_iteration = 0

    #learn strategy learn always all constraints until they are satisfied
    if learnstrategy == "1":
        already_visited_indizes = []
        already_visited_cluster = []
        already_visited_indizes_dict = {}
        for x in range(len(correct_classes)):

            if(ari > ari_cut_off or x >= len(correct_classes)):
                assignments = x
                break

            start_time = time.perf_counter()

            for index, value in enumerate(clustering_result):
                if value != correct_classes[index] and already_visited_indizes_dict.get(index) == None:
                    already_visited_indizes.append(index)
                    already_visited_cluster.append(correct_classes[index])
                    already_visited_indizes_dict[index] = correct_classes[index]
                    break

            indizes_shuffled, cluster_shuffled = shuffle(already_visited_indizes, already_visited_cluster, random_state=random.randint(1, 1000))

            for classVal, model in modelDict.items():

                for i, visted_index in enumerate(indizes_shuffled):
                    if(learning_method == "modifiedPegasos"):
                        if(classVal == cluster_shuffled[i]):
                            if model.predictSingle(X[visted_index]) != 1:
                                model.learnConstraint(X[visted_index], 1)
                                counter_num_of_modified_svm_steps_in_iteration = counter_num_of_modified_svm_steps_in_iteration + 1
                        else:
                            if model.predictSingle(X[visted_index]) != -1:
                                model.learnConstraint(X[visted_index], -1)
                                counter_num_of_modified_svm_steps_in_iteration = counter_num_of_modified_svm_steps_in_iteration + 1
                    elif learning_method == "pegasos":
                        if(classVal == cluster_shuffled[i]):
                            while model.predictSingle(X[visted_index]) != 1:
                                model.learnSingle(X[visted_index], 1)
                                counter_num_of_normal_svm_steps_in_iteration = counter_num_of_normal_svm_steps_in_iteration + 1
                        else:
                            while model.predictSingle(X[visted_index]) != -1:
                                model.learnSingle(X[visted_index], -1)
                                counter_num_of_normal_svm_steps_in_iteration = counter_num_of_normal_svm_steps_in_iteration + 1

                    else:
                        print("Error: ML method not recognized")
                        exit(-1)

            best_class_map = {}
            for classVal, model in modelDict.items():
                get_best_class(X, classVal, model, best_class_map)

            apply_learned_pegasos_model(clustering_result, best_class_map)

            end_time = time.perf_counter()
            time_machine_learning.append(end_time - start_time)

            ari = adjusted_rand_score(clustering_result, correct_classes)
            ml_ari_counter.append(x+1)
            ml_ari.append(ari)

    #learn strategy learn one by one
    if learnstrategy == "2":
        for x in range(len(correct_classes)):

            if(ari > ari_cut_off or x >= len(correct_classes)):
                assignments = x
                break

            start_time = time.perf_counter()

            for index, value in enumerate(clustering_result):
                if value != correct_classes[index]:
                    for classVal, model in modelDict.items():
                        if correct_classes[index] == classVal:
                            if(learning_method == "modifiedPegasos"):
                                if model.predictSingle(X[index]) != 1:
                                    model.learnConstraint(X[index], 1)
                                    counter_num_of_modified_svm_steps_in_iteration = counter_num_of_modified_svm_steps_in_iteration + 1
                                    if(model.predictSingle(X[index]) != 1):
                                      print("Error")
                            elif learning_method == "pegasos":
                                while model.predictSingle(X[index]) != 1:
                                    model.learnSingle(X[index], 1)
                                    counter_num_of_normal_svm_steps_in_iteration = counter_num_of_normal_svm_steps_in_iteration + 1
                            else:
                                print("Error: ML method not recognized")
                                exit(-1)
                        else:
                            if(learning_method == "modifiedPegasos"):
                                if model.predictSingle(X[index]) != -1:
                                    model.learnConstraint(X[index], -1)
                                    counter_num_of_modified_svm_steps_in_iteration = counter_num_of_modified_svm_steps_in_iteration + 1
                                    if(model.predictSingle(X[index]) != -1):
                                        print("Error")
                            elif learning_method == "pegasos":
                                while model.predictSingle(X[index]) != -1:
                                    model.learnSingle(X[index], -1)
                                    counter_num_of_normal_svm_steps_in_iteration = counter_num_of_normal_svm_steps_in_iteration + 1
                            else:
                                print("Error: ML method not recognized")
                                exit(-1)
                    break
                if(index == len(clustering_result)-1):
                    break


            best_class_map = {}
            for classVal, model in modelDict.items():
                get_best_class(X, classVal, model, best_class_map)

            apply_learned_pegasos_model(clustering_result, best_class_map)

            end_time = time.perf_counter()
            time_machine_learning.append(f"{end_time - start_time:.6f}")

            ari = adjusted_rand_score(clustering_result, correct_classes)
            ml_ari_counter.append(x+1)
            ml_ari.append(ari)


    if(ari <= ari_cut_off):
        assignments = len(correct_classes)

    num_of_ml.append(assignments)
    num_of_normal_svm_steps.append(counter_num_of_normal_svm_steps_in_iteration)
    num_of_modified_svm_steps.append(counter_num_of_modified_svm_steps_in_iteration)
    output_title = f'{os.path.basename(args.input)}_strat_{learnstrategy}_method_{learning_method}_descriptor_{descriptor}'
    with open(f'{output}'"ml_ari_result_"f'{output_title}'".csv", "a") as f:
        line_str = output_title + ","
        if(learning_method == "modifiedPegasos"):
            line_str += ','.join(map(str, ml_ari))
        else:

            line_str += ','.join(map(str, ml_ari))
        f.write(f"{line_str}\n")

    with open(f'{output}'"manual_ari_result_"f'{output_title}'".csv", "a") as f:
        line_str = output_title + ","
        line_str += ','.join(map(str, manual_ari))
        f.write(f"{line_str}\n")

    with open(f'{output}'"time_"f'{output_title}'".csv", "a") as f:
        line_str = output_title + ","
        line_str += ','.join(map(str, time_machine_learning))
        f.write(f"{line_str}\n")


iterations_arr = np.arange(iterations)
output_title = f'{os.path.basename(args.input)}_strat_{learnstrategy}_method_{learning_method}_descriptor_{descriptor}'
with open(f'{output}'"result.csv", "a") as f:
    line_str = output_title + ","
    line_str += "manual"
    for i in num_of_man:
       line_str += f',{i}'
    f.write(f"{line_str}\n")

    line_str = output_title + ","
    line_str += "ml"
    for i in num_of_ml:
       line_str += f',{i}'
    f.write(f"{line_str}\n")

    line_str = output_title + ","
    line_str += "difference (ml-manual)"
    for index, iteration in enumerate(iterations_arr):
        line_str += f',{num_of_ml[index]-num_of_man[index]}'
    f.write(f"{line_str}\n")

with open(f'{output}'"ml_difference_result.csv", "a") as f:
    line_str = output_title + ","
    if(learning_method == "modifiedPegasos"):
        line_str += ','.join(map(str, num_of_modified_svm_steps))
    else:

        line_str += ','.join(map(str, num_of_normal_svm_steps))
    f.write(f"{line_str}\n")