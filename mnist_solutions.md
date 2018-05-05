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
    val_loss: 0.3879
     val_acc: 0.8933
        loss: 0.3728
         acc: 0.8975 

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
    [1,] 5.994437e-03 3.754351e-04 2.702097e-02 0.0565740541 8.042186e-01
    [2,] 4.860520e-05 9.448650e-01 2.261523e-02 0.0041486267 3.331213e-04
    [3,] 6.433248e-05 9.619350e-01 4.553832e-03 0.0060856342 5.288771e-04
    [4,] 5.842413e-05 2.240734e-05 1.162374e-03 0.0000443551 9.839597e-01
    [5,] 9.867595e-01 2.246917e-06 2.947536e-05 0.0004939275 1.041897e-06
    [6,] 1.886666e-03 3.708905e-06 6.119788e-02 0.0641240627 3.087090e-06
                 [,6]         [,7]         [,8]         [,9]        [,10]
    [1,] 0.0066377250 1.508564e-02 0.0095063876 1.211752e-02 6.246913e-02
    [2,] 0.0033226511 4.492600e-04 0.0036873256 2.021307e-02 3.171145e-04
    [3,] 0.0047890986 1.580241e-03 0.0074149333 1.057858e-02 2.469474e-03
    [4,] 0.0020563952 6.690080e-03 0.0001175427 2.093822e-03 3.794897e-03
    [5,] 0.0124630406 9.832232e-06 0.0001459070 8.123893e-05 1.383178e-05
    [6,] 0.0001268201 2.689260e-07 0.8684740067 3.492843e-03 6.905646e-04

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
            1  1129    0    7    3    6   11   12    2   19    2
            2     0 1337    6    3    0   10    0    2   18    2
            3    16   16 1016   23   25    5   27   21   23   12
            4     7   11   29 1066    1   52   12   18   25   10
            5     3   13    8    0 1034    1   17    3   15   63
            6    20   16   12   44   18  918   17    5   37   20
            7    12    6   12    1    8   21 1101    0   10    1
            8    15   12   27    5   17    1    0 1150    4   49
            9     6   28   13   33   11   34   11    2  969   20
            10    9    9   11   16   62   12    2   36   17  999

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
    val_loss: 0.3879
     val_acc: 0.8933
        loss: 0.3728
         acc: 0.8975
