MNIST with R Keras (solutions)
================
Tuomo Nieminen
May 4, 2018

-   [MNIST Data](#mnist-data)
    -   [Load the MNIST data](#load-the-mnist-data)
    -   [Explore the data](#explore-the-data)
    -   [Reshaping](#reshaping)
    -   [Train and test split](#train-and-test-split)
-   [Neural Network Model for Classification](#neural-network-model-for-classification)
    -   [Define the structure for a neural network](#define-the-structure-for-a-neural-network)
    -   [Compile the model](#compile-the-model)
    -   [Train the model](#train-the-model)
-   [Model Performance](#model-performance)
    -   [Training history](#training-history)
    -   [Predicting](#predicting)
    -   [Confusion matrix](#confusion-matrix)
    -   [Accuracy](#accuracy)

MNIST Data
==========

### Load the MNIST data

Load the mnist dataset as `X` and `y` r-objects.

``` r
library(keras)

mnist <- dataset_mnist()
X <- mnist$train$x
y <- mnist$train$y
```

### Explore the data

Explore the objects with `str()` or other suitable R commands. What are their dimensionalities?

``` r
str(X) # images (n, 28, 28)
```

     int [1:60000, 1:28, 1:28] 0 0 0 0 0 0 0 0 0 0 ...

``` r
str(y) # labels (n)
```

     int [1:60000(1d)] 5 0 4 1 9 2 1 3 1 4 ...

Distribution of labels

``` r
table(y)
```

    y
       0    1    2    3    4    5    6    7    8    9 
    5923 6742 5958 6131 5842 5421 5918 6265 5851 5949 

Plot some of the images. Is there anything strange about the images from a human perspective? How about from a computer/algorithmic perspective?

``` r
par(mfrow = c(4,4), mar = c(0,0,0,0), xaxt = "n", yaxt = "n")
indices <- sample(1:nrow(X), 16)
for(i in indices)
  image(X[i, , ], col = grey(seq(1,0, length = 256)))
```

![16 randomly sampled digits from the MNIST dataset](/home/tuomo/GitHub/school/casi.wiki/mnist_solutions_files/figure-markdown_github/unnamed-chunk-4-1.png)

### Reshaping

Reshape both the X and the y arrays by collapsing X into a matrix and by expanding y to a hot-one encoded matrix.

``` r
X_ <- array_reshape(X, c(nrow(X), 784)) # reshape X to (n, 784) matrix
X_ <- X_ / 255 # rescale to 0...1
y_ <- to_categorical(y) # hot-one encode y
```

Now look at the first couple observations in `y_`. What is the format of the labels? What is hot-one encoding?

``` r
colnames(y_) <- 0:9
head(y_) %>% knitr::kable()
```

|    0|    1|    2|    3|    4|    5|    6|    7|    8|    9|
|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
|    0|    0|    0|    0|    0|    1|    0|    0|    0|    0|
|    1|    0|    0|    0|    0|    0|    0|    0|    0|    0|
|    0|    0|    0|    0|    1|    0|    0|    0|    0|    0|
|    0|    1|    0|    0|    0|    0|    0|    0|    0|    0|
|    0|    0|    0|    0|    0|    0|    0|    0|    0|    1|
|    0|    0|    1|    0|    0|    0|    0|    0|    0|    0|

### Train and test split

Split the data into train and test sets

``` r
n <- nrow(X_)
train_indices <- sample(1:n, n*0.8)

x_train <- X_[train_indices , ]
y_train <- y_[train_indices, ]

x_test <- X_[-train_indices , ]
y_test <- y_[-train_indices, ]
```

Neural Network Model for Classification
=======================================

### Define the structure for a neural network

Use the Keras sequential model to define a neural network model.

``` r
model <- keras_model_sequential() 
model %>% 
  layer_dense(input_shape = c(784), units = 64, activation = 'relu') %>% 
  layer_dense(units = 10, activation = 'softmax')
```

### Compile the model

Define the loss function and the optimizer algorithm.

``` r
model %>% compile(
  loss = 'categorical_crossentropy',
  optimizer = optimizer_sgd(),
  metrics = c('accuracy')
)
```

### Train the model

Train the model on 20 epochs by inputting data in batches of 480 observations.

``` r
history <- model %>% fit(
  x_train, y_train, 
  epochs = 20, 
  batch_size = 480, 
  validation_data = list(x_test, y_test),
  verbose = 2
)
```

Model Performance
=================

### Training history

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3723
     val_acc: 0.8978
        loss: 0.3791
         acc: 0.8962 

``` r
plot(history)
```

![](/home/tuomo/GitHub/school/casi.wiki/mnist_solutions_files/figure-markdown_github/unnamed-chunk-12-1.png)

### Predicting

Use the model to predict labels on the test data.

``` r
predicted_proba <- model %>% predict(x_test)
head(predicted_proba)
```

                 [,1]         [,2]         [,3]         [,4]         [,5]
    [1,] 9.963520e-01 2.266142e-07 7.451954e-05 0.0001590109 1.895898e-06
    [2,] 5.702441e-05 1.143195e-05 1.349293e-03 0.0009350425 9.757333e-01
    [3,] 1.965162e-03 7.942540e-03 1.783908e-02 0.0114368536 2.484095e-01
    [4,] 2.339630e-04 9.349228e-01 1.630693e-02 0.0084050139 1.109227e-03
    [5,] 9.920326e-01 1.312696e-08 4.806684e-06 0.0004057156 1.640544e-07
    [6,] 1.226105e-03 2.206936e-06 6.883704e-04 0.0001458230 2.743935e-04
                 [,6]         [,7]         [,8]         [,9]        [,10]
    [1,] 0.0031981484 4.146716e-05 6.413060e-05 8.595169e-05 2.261184e-05
    [2,] 0.0001776392 1.723501e-03 1.377462e-04 9.805331e-04 1.889431e-02
    [3,] 0.0115898931 7.551884e-03 5.459982e-02 8.473343e-02 5.539319e-01
    [4,] 0.0016608480 9.795940e-04 3.460232e-03 3.049055e-02 2.430917e-03
    [5,] 0.0070966166 5.238796e-08 9.650283e-05 3.376661e-04 2.582332e-05
    [6,] 0.0012206354 9.959259e-01 2.150808e-06 2.444368e-04 2.699787e-04

The predictions are given as a vector of probabilities for each label ("soft" predictions). A simple way to evaluate model performance is by converting to "hard" predictions and then comparing to the actual labels. Convert both the probability predictions and the hot-one encoded test labels to vectors of label indeces.

``` r
predicted_label <- max.col(predicted_proba)
true_label <- max.col(y_test)
```

### Confusion matrix

A confusion matrix is a cross-tabulation of the true labels and the predicted labels. Compute that matrix.

``` r
confusion <- table(true_label, predicted_label)
confusion
```

              predicted_label
    true_label    1    2    3    4    5    6    7    8    9   10
            1  1117    0    5    4    3   10   14    2   10    3
            2     0 1350    6    7    0   14    1    4   12    2
            3     8   17 1056   18   15    7   23   20   47    8
            4     7    7   21 1048    2   42    7   13   27   24
            5     1    6   12    1 1048    2   17    2   16   53
            6    30   17    4   54   19  854   18    4   38   18
            7    10    7   12    0    9   24 1098    1    8    0
            8     3   17   22    6   13    4    0 1115    5   41
            9     7   24   17   40   12   43    8    6 1063   27
            10    8    2    9   16   51    7    1   34   11 1024

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.

``` r
acc <- sum(diag(confusion)) / sum(confusion)
acc
```

    [1] 0.89775

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3723
     val_acc: 0.8978
        loss: 0.3791
         acc: 0.8962
