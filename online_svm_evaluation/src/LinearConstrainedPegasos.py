import numpy as np
import math
from sklearn.utils import shuffle
import random


class LinearConstrainedPegasos:

  def __init__(self, featureMatrix : np.matrix, labelVector: np.array, m_lambda = 2.0, m_projectionStep = False, learnConstraints=False):
    assert featureMatrix.shape[0] == labelVector.shape[0], 'Number of rows in matrix does not match number of elements in labelVector'
    self.m_iterations = featureMatrix.shape[0]
    self.m_lambda = m_lambda
    self.m_projectionStep = m_projectionStep
    self.m_weights = np.zeros(featureMatrix.shape[1] + 1)
    if learnConstraints == True:
      self.learnConstraints(featureMatrix, labelVector)
    else:
      self.learn(featureMatrix, labelVector)

  def getWeights(self):
    return self.m_weights

  def learnSingle(self, X:np.array, y:int):
    assert X.shape[0] == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'
    assert y == -1 or y == 1, 'only label of 0 or 1 is allowed'
    eta = 1 / (self.m_lambda * self.m_iterations)
    self.update(X, y, eta)
    self.m_iterations = self.m_iterations + 1

  def learn(self, X : np.matrix, y: np.array):
    assert X.shape[0] == y.shape[0], 'Number of rows in matrix does not match number of elements in labelVector'
    assert X.shape[1] == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'
    X, y = shuffle(X, y, random_state=random.randint(1, 1000))
    for i, label in enumerate(y):
      self.learnSingle(X[i], label)
    return self.m_weights

  def learnConstraint(self, featureVec, label):
    assert len(featureVec) == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'

    eta = 1 / (self.m_lambda * self.m_iterations)
    c = (1 / label - (1 - eta * self.m_lambda) * np.dot(self.m_weights, np.append(featureVec,0))) \
        / (label * eta * np.linalg.norm(np.append(featureVec,0))**2)
    self.update(featureVec, label, eta, c)
    self.m_iterations = self.m_iterations + 1

  def learnConstraints(self, X : np.matrix, y: np.array):
    assert X.shape[0] == y.shape[0], 'Number of rows in matrix does not match number of elements in labelVector'
    assert X.shape[1] == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'
    X, y = shuffle(X, y, random_state=random.randint(1, 1000))
    for i, label in enumerate(y):
      if self.m_weights.any() == 0:
        self.learnSingle(X[i], label)
      else:
        self.learnConstraint(X[i], label)
    return self.m_weights

  def update(self, X, label, eta, c = 1):
    assert len(X) == len(self.m_weights) - 1, 'The length of the feature vector has not the same length as the weight vector'
    featureVec = np.append(X, 0)
    dotproduct = np.dot(self.m_weights, featureVec)
    if label * dotproduct < 1:
      self.m_weights = (1 - eta * self.m_lambda) * self.m_weights + \
      c * eta * label * featureVec
    else:
      self.m_weights = (1 - eta * self.m_lambda) * self.m_weights

    if self.m_projectionStep:
      val = (1 / math.sqrt(self.m_lambda)) / np.linalg.norm(self.m_weights)
      if 1 > val:
        self.m_weights = self.m_weights * val

  def predictSingle(self, X : np.matrix):
    assert X.shape[0] == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'

    if(np.dot(np.append(X,0), self.m_weights) >= 0):
      return 1
    else:
      return -1

  def predictSingleAbsoluteValue(self, X : np.matrix):
    assert X.shape[0] == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'

    return np.dot(np.append(X,0), self.m_weights)


  def predict(self, X : np.matrix):
    assert X.shape[1] == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'
    labels = np.zeros(X.shape[0])
    for i, featureVec in enumerate(X):
      labels[i] = self.predictSingle(featureVec)
    return labels

  def predictAbsoluteValue(self, X : np.matrix):
    assert X.shape[1] == len(self.m_weights)-1, 'The length of the feature vector has not the same length as the weight vector'
    labels = np.zeros(X.shape[0])
    for i, featureVec in enumerate(X):
      labels[i] = self.predictSingleAbsoluteValue(featureVec)
    return labels


