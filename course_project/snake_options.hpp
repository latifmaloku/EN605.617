#pragma once

#include "snake_constants.hpp"

struct SnakeOptions
{
    double alpha = SnakeConstants::DEFAULT_ALPHA;
    double beta = SnakeConstants::DEFAULT_BETA;
    double gamma = SnakeConstants::DEFAULT_GAMMA;
    double balloonWeight = SnakeConstants::BALLOON_WEIGHT;
    int windowRadius = SnakeConstants::WINDOW_RADIUS;
    int resampleInterval = SnakeConstants::RESAMPLE_INTERVAL;
    float resampleSpacing = SnakeConstants::RESAMPLE_SPACING;
    float initialResampleSpacing = SnakeConstants::INITIAL_RESAMPLE_SPACING;
    float gaussianSigma = SnakeConstants::GAUSSIAN_SIGMA;
    int maxIterations = SnakeConstants::RUN_MAX_ITERATIONS;
};
