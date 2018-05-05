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
indices <- sample(1:nrow(X), 16)
par(mfrow = c(4,4), mar = c(0,0,0,0), xaxt = "n", yaxt = "n")
for(i in indices)
  image(X[i, , ], col = grey(seq(1,0, length = 256)))
```

![16 randomly sampled digits from the MNIST dataset](mnist_solutions_files/figure-markdown_github/unnamed-chunk-4-1.png)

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
    val_loss: 0.3746
     val_acc: 0.8932
        loss: 0.3782
         acc: 0.896 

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

                 [,1]         [,2]         [,3]        [,4]         [,5]
    [1,] 9.392834e-05 9.558282e-01 1.081515e-02 0.007915506 2.729932e-04
    [2,] 9.156318e-05 9.509876e-01 3.588757e-03 0.011043164 4.897396e-04
    [3,] 8.365654e-05 1.620741e-06 1.455395e-03 0.001434905 9.550707e-01
    [4,] 2.188024e-02 1.745301e-01 1.828332e-01 0.056765106 3.246943e-03
    [5,] 8.470780e-06 4.109991e-08 3.199987e-05 0.999787629 1.204005e-07
    [6,] 1.553129e-05 9.730386e-01 2.672711e-03 0.009419889 8.814511e-05
                 [,6]         [,7]         [,8]         [,9]        [,10]
    [1,] 2.345116e-03 7.939957e-04 1.860658e-03 1.919334e-02 8.811646e-04
    [2,] 1.074514e-02 2.403800e-03 5.618969e-03 9.214018e-03 5.817169e-03
    [3,] 1.678596e-04 1.073277e-03 1.269354e-04 1.180277e-03 3.940524e-02
    [4,] 1.757440e-01 2.288086e-01 5.639627e-02 6.348244e-02 3.631311e-02
    [5,] 8.351626e-05 1.124451e-09 1.448578e-05 6.518504e-05 8.520055e-06
    [6,] 2.083669e-03 7.254316e-04 2.633550e-03 7.369897e-03 1.952800e-03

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
            1  1142    0    2    5    5    9    8    2   14    2
            2     0 1299    5    8    2    8    3    4   17    2
            3    12   14  992   21   28    2   24   17   29    6
            4     6   10   41 1078    1   57    9   15   28   14
            5     2    7    8    0 1052    3   16    1   13   66
            6    22   12   13   47   18  894   20    3   40   24
            7    17   10   12    0   13   28 1060    0   10    0
            8    14    9   17    3    9    2    2 1147    7   46
            9     5   24   18   38    3   40   16    8  994   32
            10    8   10    5   18   50   11    2   34   15 1061

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.

``` r
acc <- sum(diag(confusion)) / sum(confusion)
acc
```

    [1] 0.89325

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3746
     val_acc: 0.8932
        loss: 0.3782
         acc: 0.896
