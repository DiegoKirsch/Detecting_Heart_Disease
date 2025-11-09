
# read the data using pandas
path = '/Users/miguel/Diego/Detecting_Heart_Disease/Detectecting_Heart_Disease-SVM/data/Heart Disease - Kaggle'
heartDisease = pd.read_csv(os.path.join(path, 'heart.csv'))

target = heartDisease['target'] # value to be predicted
inputs = heartDisease.drop(['target'], axis = 1 ) # drop the target column

x_train, x_test, y_train, y_test = train_test_split(inputs, # independent or x values
                                                    target, # dependent or x values
                                                    test_size = 0.2, # split the data into 80% training set and 20% test set
                                                    random_state = 365, # for reproducibility
                                                    stratify = target   # get a balance both in the training and test set
                                                      )

scaling = MinMaxScaler().fit(x_train) # scaling the training set
x_train_rescaled = scaling.transform(x_train) # transform the scaled data

svc = svm.SVC(C = 100, gamma=1, kernel='rbf').fit(x_train_rescaled, y_train) # fit the model on the x_train_rescaled, y_train

y_pred_test = svc.predict(scaling.transform(x_test)) # predict test transform

# print a summary classification_report
print(classification_report(y_test, y_pred_test, target_names = ["Not-present", 'present']))


#               precision    recall  f1-score   support

#  Not-present       1.00      1.00      1.00       100
#      present       1.00      1.00      1.00       105

#     accuracy                           1.00       205
#    macro avg       1.00      1.00      1.00       205
# weighted avg       1.00      1.00      1.00       205
