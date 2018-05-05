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

Plot a random sample of 16 images in grey scale using the `image()` function.

``` r
par(mfrow = c(4, 4), mar = c(0,0,0,0), yaxt = "n", xaxt = "n")

for(i in sample(1:nrow(X), 16))
  image(X[i, , ], col = grey(seq(1,0, length = 256)))
```

![](mnist_solutions_files/figure-markdown_github/unnamed-chunk-4-1.png)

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

Use the Keras sequential model to define a neural network model. The input shape is (n, 784).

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
     val_acc: 0.8971
        loss: 0.3744
         acc: 0.898 

``` r
plot(history)
```

![](mnist_solutions_files/figure-markdown_github/unnamed-chunk-12-1.png)

### Predicting

Use the model to predict labels on the test data.

``` r
predicted_proba <- model %>% predict(x_test)
head(predicted_proba)
```

                 [,1]         [,2]        [,3]         [,4]         [,5]         [,6]         [,7]         [,8]
    [1,] 1.180790e-04 9.422532e-01 0.020313276 3.894108e-03 0.0005289073 6.958591e-04 0.0003932281 1.452262e-03
    [2,] 9.823309e-06 3.924187e-06 0.001027054 3.891019e-04 0.9806054831 2.245608e-05 0.0012445082 3.479223e-05
    [3,] 2.066186e-03 8.074437e-02 0.015878672 4.481054e-03 0.1163517982 8.176283e-03 0.0118138939 4.644641e-01
    [4,] 6.207876e-03 4.647031e-02 0.028270369 1.350300e-01 0.0194128547 6.890020e-01 0.0060512484 2.904092e-02
    [5,] 1.906225e-05 1.103189e-04 0.015096934 2.135085e-04 0.0002910172 3.117234e-03 0.9764595628 7.313468e-07
    [6,] 2.271508e-03 5.008486e-06 0.008334023 6.684264e-05 0.0070067565 2.095835e-03 0.9722228646 2.257095e-04
                 [,9]        [,10]
    [1,] 0.0301207807 0.0002303178
    [2,] 0.0004016467 0.0162612963
    [3,] 0.2132798135 0.0827438310
    [4,] 0.0347297005 0.0057846080
    [5,] 0.0045696045 0.0001220211
    [6,] 0.0024556993 0.0053158388

Convert both the probability predictions and the hot-one encoded test labels to vectors of label indeces.

``` r
predicted_label <- max.col(predicted_proba)
true_label <- max.col(y_test)
```

### Confusion matrix

A confusion matrix is a cross-tabulation of the true labels and the predicted labels.

``` r
confusion <- table(true_label, predicted_label)
confusion
```

              predicted_label
    true_label    1    2    3    4    5    6    7    8    9   10
            1  1137    0    5    4    2    6    9    0   12    3
            2     0 1300    8    7    0    9    1    4   11    3
            3    16   17 1006   19   29    2   17   26   32    7
            4     8    4   33 1095    0   48    9   18   28   13
            5     1    7    8    2 1050    2   16    2   17   58
            6    14   14    9   46   12  871   24    8   36    9
            7    17    4   17    2   12   19 1079    1   12    0
            8     7   20   18    2   17    2    1 1138    3   37
            9     9   36   20   35    6   41   19    8 1013   20
            10   10    8    7   20   48   10    1   37   14 1076

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.

``` r
acc <- sum(diag(confusion)) / sum(confusion)
acc
```

    [1] 0.8970833

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3723
     val_acc: 0.8971
        loss: 0.3744
         acc: 0.898
