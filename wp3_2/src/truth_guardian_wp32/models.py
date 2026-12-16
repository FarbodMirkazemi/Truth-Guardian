"""One-dimensional nonnegative learned response-risk fusion,not NLI label calibration."""
import numpy as np
from sklearn.base import BaseEstimator,ClassifierMixin
class NonnegativeFusion(ClassifierMixin,BaseEstimator):
 def __init__(self,indices,regularization=.01):self.indices=indices;self.regularization=regularization
 def fit(self,X,y):
  x=np.asarray(X);a,b=x[:,self.indices[0]],x[:,self.indices[1]];d=a-b;r=self.regularization;self.weight_=float(np.clip((np.mean(d*(np.asarray(y)-b))+.5*r)/(np.mean(d*d)+r),0,1));self.classes_=np.array([0,1]);self.n_features_in_=x.shape[1];return self
 def predict_proba(self,X):
  x=np.asarray(X);s=np.clip(self.weight_*x[:,self.indices[0]]+(1-self.weight_)*x[:,self.indices[1]],0,1);return np.c_[1-s,s]
 def predict(self,X):return(self.predict_proba(X)[:,1]>=.5).astype(int)
