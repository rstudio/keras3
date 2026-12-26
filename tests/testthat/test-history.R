context("history")


test_succeeds("as.data.frame works for history with early stopping", {

  early_stop <- callback_early_stopping(monitor = "loss", patience = 1)

  model <- keras_model_sequential(input_shape = 1) %>%
    layer_dense(1)

  model %>% compile(loss = "mse", optimizer = "adam")

  x = matrix(runif(100), ncol = 1)

  history <- model %>% fit(
    x = x,
    y = x[,1] + rnorm(100, 0.1),
    epochs = 500,
    validation_split = 0.2,
    verbose = 0,
    callbacks = list(early_stop)
  )

  expect_error(
    d <- as.data.frame(history),
    regexp = NA
  )

  expect_error(
    plot(history),
    regexp = NA
  )

})

test_that("history plots use completed epochs after early stopping", {
  skip_if_not_installed("ggplot2")
  history <- keras_training_history(
    params = list(epochs = 100L, do_validation = TRUE),
    metrics = list(loss = c(3, 2, 1), val_loss = c(4, 3, 2))
  )

  p <- plot(history, method = "ggplot2", smooth = TRUE)
  expect_equal(p$data$epoch, rep(1:3, 2))
  expect_equal(length(p$layers), 1L)
  expect_equal(history$params$epochs, 100L)
})
