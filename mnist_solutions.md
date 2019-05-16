MNIST with R Keras (solutions)
================
Tuomo Nieminen
updated on: 2019-05-16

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
N <- dim(X)[1]
NC <- dim(X)[2] * dim(X)[3]

X_ <- array_reshape(X, c(N, NC)) # reshape X to (N, 784) matrix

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
train_indices <- sample(1:N, N*0.8)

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
  layer_dense(input_shape = dim(x_train)[-1], units = 64, activation = 'relu') %>% 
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

    Trained on 48,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
        loss: 0.3729
         acc: 0.8975
    val_loss: 0.3811
     val_acc: 0.8953 

Plot the accuracy and loss for each pass of the complete dataset, for both train and test data.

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

|     0|     1|     2|     3|     4|     5|    6|     7|     8|     9|  label|
|-----:|-----:|-----:|-----:|-----:|-----:|----:|-----:|-----:|-----:|------:|
|  0.01|  0.00|  0.81|  0.01|  0.00|  0.00|    0|  0.01|  0.05|  0.12|      2|
|  0.00|  0.00|  0.00|  0.00|  0.98|  0.00|    0|  0.00|  0.00|  0.01|      4|
|  0.00|  0.95|  0.00|  0.01|  0.00|  0.02|    0|  0.00|  0.02|  0.00|      1|
|  0.01|  0.00|  0.92|  0.04|  0.00|  0.00|    0|  0.02|  0.01|  0.00|      2|
|  0.00|  0.05|  0.00|  0.04|  0.02|  0.03|    0|  0.30|  0.07|  0.47|      9|
|  0.00|  0.00|  0.00|  0.00|  0.97|  0.00|    0|  0.00|  0.00|  0.02|      4|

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
            1  1134    0   11    7    1    8    7    2   12    1
            2     0 1314   11    5    1    8    0    3   13    1
            3     9   23 1021   24   22    5   27   18   35    9
            4     6    7   29 1084    1   65    8   25   24   15
            5     2    4   10    0 1038    1   18    2    8   62
            6    14   10    4   43   15  906   26    9   33   26
            7    13    1   18    1   11   22 1102    0   11    1
            8     9   19   21    5   16    2    0 1128    3   38
            9     3   32   19   42    5   35    7    4  965   27
            10    9    6   12   17   59   11    0   41    7 1051

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.

``` r
acc <- sum(diag(confusion)) / sum(confusion)
acc
```

    [1] 0.89525

``` r
history
```

    Trained on 48,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
        loss: 0.3729
         acc: 0.8975
    val_loss: 0.3811
     val_acc: 0.8953
