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
    val_loss: 0.3771
     val_acc: 0.8948
        loss: 0.3885
         acc: 0.8945 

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

                 [,1]         [,2]         [,3]         [,4]         [,5]
    [1,] 3.424485e-03 1.194177e-03 0.8345735073 1.085786e-02 0.0022062343
    [2,] 2.049613e-04 1.537465e-05 0.0005118355 4.969827e-05 0.9811500311
    [3,] 1.309624e-04 9.532775e-01 0.0024308804 7.524709e-03 0.0003836263
    [4,] 6.344297e-03 2.049615e-04 0.9399586320 1.967516e-02 0.0028007089
    [5,] 1.413920e-03 7.128569e-02 0.0040243077 4.709109e-02 0.0145792617
    [6,] 2.221648e-05 1.474275e-06 0.0010584360 3.694153e-04 0.9678714871
                 [,6]        [,7]         [,8]        [,9]       [,10]
    [1,] 2.711787e-03 0.012417361 0.0168209393 0.041129988 0.074663684
    [2,] 2.424774e-03 0.003592058 0.0008239390 0.005260785 0.005966668
    [3,] 7.494454e-03 0.003347734 0.0028445467 0.019807156 0.002758486
    [4,] 6.073585e-04 0.003476617 0.0164459236 0.007704485 0.002781858
    [5,] 4.067557e-02 0.003847483 0.2601587772 0.113601334 0.443322599
    [6,] 6.342742e-05 0.002247706 0.0001351534 0.001280843 0.026949674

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
            1  1131    0    3    2    5   13   15    2    8    3
            2     0 1280   12    6    1   11    2    1   17    2
            3    16   12  987   24   28    1   36   16   30    2
            4     5    6   29 1129    3   51    4   27   29   15
            5     0    6    3    1 1015    1   23    1   13   70
            6    20    7   10   61   17  909   25    7   38   17
            7    11    4    8    2    9   16 1152    0   13    0
            8    10   29   10    6   19    2    1 1110    2   53
            9     9   21   16   32   12   23   16    6  970   33
            10   12   10    8   18   38    7    4   37    8 1055

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.

``` r
acc <- sum(diag(confusion)) / sum(confusion)
acc
```

    [1] 0.8948333

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3771
     val_acc: 0.8948
        loss: 0.3885
         acc: 0.8945
