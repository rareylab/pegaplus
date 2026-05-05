import numpy as np
import pandas as pd
import pickle
from src.LinearConstrainedPegasos import LinearConstrainedPegasos
from scipy.optimize import linear_sum_assignment

def learnPegasos(X, y, class_to_learn, m_lambda=2):
    y_to_learn = np.zeros(y.shape[0])
    for i, label in enumerate(y):
        if(label == class_to_learn):
            y_to_learn[i] = 1
        else:
            y_to_learn[i] = -1
    return LinearConstrainedPegasos(X, y_to_learn,m_lambda)

def get_best_class(feature_matrix, y, pegasos, best_class_map):
    absoluteValueArray = pegasos.predictAbsoluteValue(feature_matrix)
    for i, absoluteValue in enumerate(absoluteValueArray):
        actualValue = best_class_map.get(i)
        if actualValue == None:
            best_class_map[i] = [y, absoluteValue]
        else:
            if(actualValue[1] < absoluteValue):
                best_class_map[i] = [y, absoluteValue]

def apply_learned_pegasos_model(old_result, best_class_map):
    for index, value in enumerate(old_result):
        val = best_class_map.get(index)
        if val == None:
            print("Error")
        old_result[index] = val[0]


def apply_pegasos_learning(dataset, feature_matrix):
    moleculeToClusterMap = {}

    for learnedModel in dataset.learnedModel.all():
        with learnedModel.model.file.open('r') as learned_model_file:
            pegasos = pickle.load(learned_model_file)
            get_best_class(feature_matrix, learnedModel.cluster, pegasos, moleculeToClusterMap)

    datasetmolecules = dataset.molecule_data.all().order_by('id')
    for i, molecule in enumerate(datasetmolecules):
        val = moleculeToClusterMap.get(i)
        if val == None:
            print("Error")
        molecule.cluster = val[0]
        molecule.color = ""
        molecule.save()


def getClusterAssignment(pred, actual):
    """
    getClusterAssignment calculates the clusterassignment
    between pred and actual
    example: input
    pred   = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    actual = [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 5, 5, 5, 5, 5]
    correct assigment is 0 -> 3; 1 -> 2; 2 -> 1 3 -> 5;
    :param pred: describe about parameter p1
    :param actual: describe about parameter p2
    :return: returns the mapping between actual and pred map[pred] = actual
    """

    data_crosstab = pd.crosstab(pred, actual,
                               margins = False)

    assignArrayPred, actualassignArray = linear_sum_assignment(data_crosstab, True)
    uniquePred = np.unique(pred)
    uniqueActual = np.unique(actual)
    mapping = {}
    for i, predCluster in enumerate(assignArrayPred):
        mapping[uniquePred[predCluster]] = uniqueActual[actualassignArray[i]]

    return mapping
