MNIST with R Keras (solutions)
================
Tuomo Nieminen
May 4, 2018

-   [MNIST Data](#mnist-data)
-   [Neural Network Model for Classification](#neural-network-model-for-classification)
-   [Model Performance](#model-performance)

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
    val_loss: 0.3825
     val_acc: 0.8944
        loss: 0.3786
         acc: 0.8972 

``` r
plot(history)
```

![](mnist_solutions_files/figure-markdown_github/unnamed-chunk-12-1.png)

### Predicting

Use the model to predict labels on the test data.

``` r
predicted_proba <- model %>% predict(x_test)
colnames(predicted_proba) <- 0:9
```

Append the true labels

``` r
predictions_labels <- cbind(round(predicted_proba, 2), label = y[-train_indices])
predictions_labels %>% head() %>% knitr::kable()
```

|     0|     1|     2|     3|     4|     5|     6|     7|     8|     9|  label|
|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|------:|
|  0.01|  0.00|  0.01|  0.36|  0.00|  0.58|  0.00|  0.01|  0.02|  0.00|      5|
|  0.00|  0.00|  0.83|  0.00|  0.01|  0.01|  0.00|  0.02|  0.01|  0.12|      2|
|  0.98|  0.00|  0.00|  0.00|  0.00|  0.02|  0.00|  0.00|  0.00|  0.00|      0|
|  0.00|  0.01|  0.03|  0.01|  0.21|  0.01|  0.02|  0.11|  0.12|  0.48|      9|
|  0.00|  0.00|  0.78|  0.14|  0.00|  0.00|  0.00|  0.00|  0.07|  0.00|      2|
|  0.00|  0.06|  0.03|  0.05|  0.00|  0.00|  0.00|  0.00|  0.87|  0.00|      8|

### Confusion matrix

A confusion matrix is a cross-tabulation of the true labels and the predicted labels.

To build it, first convert both the probability predictions and the hot-one encoded test labels to vectors of label indeces.

``` r
predicted_label <- max.col(predicted_proba)
true_label <- max.col(y_test)
```

Cross-tabulate predicted labels and true labels.

``` r
confusion <- table(true_label, predicted_label)
confusion
```

              predicted_label
    true_label    1    2    3    4    5    6    7    8    9   10
            1  1115    0    4    5    2    7    8    2   14    2
            2     0 1305    8   13    2   10    2    1   12    0
            3     9   19 1024   23   22    3   32   19   26   13
            4     4    4   42 1044    0   57    8   23   27   16
            5     3    6    9    1 1072    1    9    3   18   54
            6    19   14   10   37   18  884   19    7   48   16
            7    10    6   11    1    9   20 1079    1   11    0
            8     8   24   21    4   21    1    1 1147    4   35
            9     6   25   19   28    5   31   16    7 1005   26
            10   12   10    6   21   55    5    1   54   21 1058

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.

``` r
acc <- sum(diag(confusion)) / sum(confusion)
acc
```

    [1] 0.8944167

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3825
     val_acc: 0.8944
        loss: 0.3786
         acc: 0.8972
