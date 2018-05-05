* [MNIST Data](#mnist-data)
    * [Load the MNIST data](#load-the mnist data)
    * [Explore the data](#explore-the data)
    * [Reshaping](#reshaping)
    * [Train and test split](#train-and test split)
* [Neural Network Model for Classification](#neural-network model for classification)
    * [Define the structure for a neural network](#define-the structure for a neural network)
    * [Compile the model](#compile-the model)
    * [Train the model](#train-the model)
* [Model Performance](#model-performance)
    * [Training history](#training-history)
    * [Predicting](#predicting)
    * [Confusion matrix](#confusion-matrix)
    * [Accuracy](#accuracy)


---
title: "MNIST with R Keras (solutions)"
subtitle: "Computer age statistical inference, University of Helsinki"
author: "Tuomo Nieminen"
date: "May 4, 2018"
output: 
  html_document:
    toc: true
    toc_depth: 2
---




# MNIST Data 

### Load the MNIST data

Load the mnist dataset as `X` and `y` r-objects.



```r
library(keras)

mnist <- dataset_mnist()
X <- mnist$train$x
y <- mnist$train$y
```


### Explore the data

Explore the objects with `str()` or other suitable R commands. What are their dimensionalities? 


```r
cat("Images: ")
```

```
Images: 
```

```r
str(X) # images (n, 28, 28)
```

```
 int [1:60000, 1:28, 1:28] 0 0 0 0 0 0 0 0 0 0 ...
```

```r
cat("\nLabels: ")
```

```

Labels: 
```

```r
str(y) # labels (n)
```

```
 int [1:60000(1d)] 5 0 4 1 9 2 1 3 1 4 ...
```

```r
cat("\nDistribution of labels: \n")
```

```

Distribution of labels: 
```

```r
table(y) # distribution of labels
```

```
y
   0    1    2    3    4    5    6    7    8    9 
5923 6742 5958 6131 5842 5421 5918 6265 5851 5949 
```


Plot some of the images. Is there anything strange about the images from a human perspective? How about from a computer/algorithmic perspective?


```r
par(mfrow = c(4,4), mar = c(0,0,0,0), xaxt = "n", yaxt = "n")
indices <- sample(1:nrow(X), 16)
for(i in indices)
  image(X[i, , ], col = grey(seq(1,0, length = 256)))
```

![16 randomly sampled digits from the MNIST dataset](figure/unnamed-chunk-3-1.png)


### Reshaping

Reshape both the X and the y arrays by collapsing X into a matrix and by expanding y to a hot-one encoded matrix.


```r
X_ <- array_reshape(X, c(nrow(X), 784)) # reshape X to (n, 784) matrix
X_ <- X_ / 255 # rescale to 0...1
y_ <- to_categorical(y) # hot-one encode y
```

Now look at the first couple observations in `y_`. What is the format of the labels? What is hot-one encoding?


```r
head(y_)
```

```
     [,1] [,2] [,3] [,4] [,5] [,6] [,7] [,8] [,9] [,10]
[1,]    0    0    0    0    0    1    0    0    0     0
[2,]    1    0    0    0    0    0    0    0    0     0
[3,]    0    0    0    0    1    0    0    0    0     0
[4,]    0    1    0    0    0    0    0    0    0     0
[5,]    0    0    0    0    0    0    0    0    0     1
[6,]    0    0    1    0    0    0    0    0    0     0
```


### Train and test split

Split the data into train and test sets


```r
n <- nrow(X_)
train_indices <- sample(1:n, n*0.8)

x_train <- X_[train_indices , ]
y_train <- y_[train_indices, ]

x_test <- X_[-train_indices , ]
y_test <- y_[-train_indices, ]
```

# Neural Network Model for Classification

### Define the structure for a neural network

Use the Keras sequential model to define a neural network model. 


```r
model <- keras_model_sequential() 
model %>% 
  layer_dense(input_shape = c(784), units = 64, activation = 'relu') %>% 
  layer_dense(units = 10, activation = 'softmax')
```

*hint* 
Complete the network definition by defining the input shape of the first dense layer. This should be the shape of the input data, ignoring the sample size dimension. e.g. if our data has 3 features, this should be a length one integer vecor with the value 3.

### Compile the model

Define the loss function and the optimizer algorithm


```r
model %>% compile(
  loss = 'categorical_crossentropy',
  optimizer = optimizer_sgd(),
  metrics = c('accuracy')
)
```

### Train the model

Train the model on 20 epochs by inputting data in batches of 480 observations.


```r
history <- model %>% fit(
  x_train, y_train, 
  epochs = 20, 
  batch_size = 480, 
  validation_data = list(x_test, y_test),
  verbose = 2
)
```


# Model Performance

### Training history


```r
history
```

```
Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
Final epoch (plot to see history):
val_loss: 0.3737
 val_acc: 0.8964
    loss: 0.3742
     acc: 0.8971 
```


```r
plot(history)
```

![plot of chunk unnamed-chunk-11](figure/unnamed-chunk-11-1.png)


### Predicting

Use the model to predict labels on the test data. 


```r
predicted_proba <- model %>% predict(x_test)
head(predicted_proba)
```

```
             [,1]         [,2]         [,3]         [,4]         [,5]
[1,] 1.214901e-04 9.449394e-01 0.0161689520 0.0064134928 0.0011048088
[2,] 1.258579e-02 1.816499e-04 0.9354444146 0.0198208671 0.0015474021
[3,] 3.849069e-05 4.927656e-05 0.0124549503 0.0002301081 0.0004951943
[4,] 6.221069e-04 1.129318e-03 0.0062995120 0.0136975311 0.0002099426
[5,] 3.481473e-04 6.078204e-04 0.0008793845 0.0113313477 0.0021700321
[6,] 9.467448e-02 4.460819e-04 0.1421375275 0.0008084318 0.6030345559
             [,6]         [,7]         [,8]        [,9]        [,10]
[1,] 0.0029099328 5.232911e-04 6.110065e-03 0.020908749 0.0007997329
[2,] 0.0003840834 7.212372e-03 1.252037e-02 0.007698143 0.0026047956
[3,] 0.0019428150 9.780228e-01 1.620097e-06 0.006577653 0.0001871561
[4,] 0.0122418385 2.362531e-04 7.121046e-04 0.960662186 0.0041891104
[5,] 0.0174759626 1.485167e-05 2.970064e-02 0.864369571 0.0731022283
[6,] 0.0010551411 9.753060e-02 2.364766e-02 0.013228643 0.0234369226
```

The predictions are given as a vector of probabilities for each label ("soft" predictions). A simple way to evaluate model performance is by converting to "hard" predictions and then comparing to the actual labels. Convert both the probability predictions and the hot-one encoded test labels to vectors of label indeces.


```r
predicted_label <- max.col(predicted_proba)
true_label <- max.col(y_test)
```

### Confusion matrix

A confusion matrix is a cross-tabulation of the true labels and the predicted labels. Compute that matrix.


```r
confusion <- table(true_label, predicted_label)
confusion
```

```
          predicted_label
true_label    1    2    3    4    5    6    7    8    9   10
        1  1175    0   12    3    0   11   16    4   17    0
        2     0 1368    8   11    1    9    2    0   19    2
        3    14   11 1052   13   26    0   25   19   29   12
        4     9   15   33 1019    2   69    6   12   23   10
        5     1    3    6    1 1040    1   20    6    8   62
        6    20   16    9   45   15  865   24   10   29   11
        7     8    4   16    0   12   15 1055    0   10    2
        8     2   23   24    4   20    3    0 1135    4   47
        9     6   31   13   30   10   30   12    7 1003   21
        10    5    8    4   25   42    8    2   50   15 1045
```

*hint*: `table()`

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.


```r
acc <- sum(diag(confusion)) / sum(confusion)
cat("Accuracy: ", acc, "\n\n")
```

```
Accuracy:  0.8964167 
```

```r
history
```

```
Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
Final epoch (plot to see history):
val_loss: 0.3737
 val_acc: 0.8964
    loss: 0.3742
     acc: 0.8971 
```


