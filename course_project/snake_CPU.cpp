#include "snake_CPU.hpp"
#include "snake_constants.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <chrono>
#include <utility>
namespace {
    using namespace SnakeConstants;

    // Stores the selected candidate point and its displacement.
    struct CpuPointUpdate
    {
        cv::Point2f point;
        float movement;
    };

    // Determines the outward normal for the current contour point.
    cv::Point2f computeOutwardNormal(const cv::Point2f &previous,
                                     const cv::Point2f &current,
                                     const cv::Point2f &next,
                                     const cv::Point2f &centroid)
    {
        const float tx = next.x - previous.x;
        const float ty = next.y - previous.y;
        const float tangentLength = std::hypot(tx, ty);
        cv::Point2f normal(0.0f, 0.0f);
        if (tangentLength <= ENERGY_EPSILON)
            return normal;

        normal.x = -ty / tangentLength;
        normal.y = tx / tangentLength;
        const float toCenterX = centroid.x - current.x;
        const float toCenterY = centroid.y - current.y;
        if (normal.x * toCenterX + normal.y * toCenterY < 0.0f)
            normal = -normal;
        return normal;
    }

    // Evaluates the local energy window and returns the lowest-energy update.
    CpuPointUpdate evolveCpuPoint(int index,
                                  const std::vector<cv::Point2f> &pointsIn,
                                  const cv::Mat &gradMag,
                                  const cv::Point2f &centroid,
                                  double alpha,
                                  double beta,
                                  double gamma,
                                  double balloonWeight,
                                  int windowRadius)
    {
        const int n = static_cast<int>(pointsIn.size());
        const int prev = (index - 1 + n) % n;
        const int next = (index + 1) % n;
        const cv::Point2f pPrev = pointsIn[prev];
        const cv::Point2f pCurr = pointsIn[index];
        const cv::Point2f pNext = pointsIn[next];
        const cv::Point2f normal =
            computeOutwardNormal(pPrev, pCurr, pNext, centroid);

        const int cols = gradMag.cols;
        const int rows = gradMag.rows;
        const int windowSize = (2 * windowRadius + 1) *
                               (2 * windowRadius + 1);
        std::vector<float> eCont(windowSize);
        std::vector<float> eCurv(windowSize);
        std::vector<float> eBalloon(windowSize);
        std::vector<float> eImg(windowSize);
        std::vector<cv::Point> candidates(windowSize);
        float maxCont = ENERGY_EPSILON;
        float maxCurv = ENERGY_EPSILON;

        int candidateIndex = 0;
        for (int dy = -windowRadius; dy <= windowRadius; ++dy)
        {
            for (int dx = -windowRadius; dx <= windowRadius; ++dx)
            {
                const int baseX = cvRound(pCurr.x);
                const int baseY = cvRound(pCurr.y);
                const int nx = std::clamp(baseX + dx, 1, cols - 2);
                const int ny = std::clamp(baseY + dy, 1, rows - 2);
                candidates[candidateIndex] = cv::Point(nx, ny);

                const float distPrevX = nx - pPrev.x;
                const float distPrevY = ny - pPrev.y;
                const float distNextX = pNext.x - nx;
                const float distNextY = pNext.y - ny;
                eCont[candidateIndex] =
                    distPrevX * distPrevX + distPrevY * distPrevY +
                    distNextX * distNextX + distNextY * distNextY;
                maxCont = std::max(maxCont, eCont[candidateIndex]);

                const float d2x = pPrev.x - 2.0f * nx + pNext.x;
                const float d2y = pPrev.y - 2.0f * ny + pNext.y;
                eCurv[candidateIndex] = d2x * d2x + d2y * d2y;
                maxCurv = std::max(maxCurv, eCurv[candidateIndex]);

                const float moveX = nx - pCurr.x;
                const float moveY = ny - pCurr.y;
                eBalloon[candidateIndex] =
                    -(moveX * normal.x + moveY * normal.y) / windowRadius;
                eImg[candidateIndex] = -gradMag.at<float>(ny, nx);
                ++candidateIndex;
            }
        }

        float bestEnergy = std::numeric_limits<float>::max();
        cv::Point2f bestPoint = pCurr;
        for (int k = 0; k < windowSize; ++k)
        {
            const float totalEnergy =
                static_cast<float>(alpha) * (eCont[k] / maxCont) +
                static_cast<float>(beta) * (eCurv[k] / maxCurv) +
                static_cast<float>(balloonWeight) * eBalloon[k] +
                static_cast<float>(gamma) * eImg[k];
            if (totalEnergy < bestEnergy)
            {
                bestEnergy = totalEnergy;
                bestPoint = cv::Point2f(
                    static_cast<float>(candidates[k].x),
                    static_cast<float>(candidates[k].y));
            }
        }

        const int movementX = cvRound(bestPoint.x) - cvRound(pCurr.x);
        const int movementY = cvRound(bestPoint.y) - cvRound(pCurr.y);
        const float movement = std::hypot(
            static_cast<float>(movementX),
            static_cast<float>(movementY));
        return {bestPoint, movement};
    }

    // Computes the gradient magnitude from an 8-bit grayscale image.
    cv::Mat computeGradientMagnitude(const cv::Mat &gray, float *weights)
    {
        // Apply Gaussian smoothing using separable filters
        cv::Mat grayFloat;
        gray.convertTo(grayFloat, CV_32F);
        cv::Mat gaussianKernel(1, GAUSSIAN_SIZE, CV_32F, weights);
        cv::Mat blurred;
        cv::sepFilter2D(grayFloat, blurred, CV_32F,
                        gaussianKernel, gaussianKernel.t(),
                        cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
        // Compute the gradients in x and y directions using Sobel operator
        cv::Mat gradX, gradY, magnitude;
        cv::Sobel(blurred, gradX, CV_32F, 1, 0, 3,
                  1.0, 0.0, cv::BORDER_REPLICATE);
        cv::Sobel(blurred, gradY, CV_32F, 0, 1, 3,
                  1.0, 0.0, cv::BORDER_REPLICATE);
        cv::magnitude(gradX, gradY, magnitude);
        // Normalize the gradient magnitude to the range [0, 1]
        double minValue = 0.0;
        double maxValue = 0.0;
        cv::minMaxLoc(magnitude, &minValue, &maxValue);
        if (maxValue > ENERGY_EPSILON)
        {
            magnitude /= static_cast<float>(maxValue);
        }
        else
        {
            magnitude.setTo(0.0f);
        }

        return magnitude;
    }

}

Snake_CPU::Snake_CPU(double alpha, double beta, double gamma,
                     double balloonWeight, int windowRadius,
                     int resampleInterval, float resampleSpacing,
                     float initialResampleSpacing, float gaussianSigma)
    : Snake_Base(alpha, beta, gamma, balloonWeight, windowRadius,
                 resampleInterval, resampleSpacing,
                 initialResampleSpacing, gaussianSigma) {}

void Snake_CPU::run(int maxIterations, float meanMovementThreshold,
                    float maxMovementThreshold, int stableChecksRequired) {
    m_lastContourUpdateTimeMilliseconds = 0.0;
    if (!canRun(maxIterations, "Snake_CPU", meanMovementThreshold,
                maxMovementThreshold, stableChecksRequired))
    {
        return;
    }
    std::cout << "CPU initial contour points: " << m_snakePoints.size()
              << '\n';
    int resamplingCount = 0;

    // Start timing the setup phase
    const auto setupStart = std::chrono::high_resolution_clock::now();
    // Compute the gradient magnitude of the image for external energy
    const cv::Mat gray = convertToGray8(m_image);
    float gaussianWeights[GAUSSIAN_SIZE];
    buildGaussianKernel(m_gaussianSigma, gaussianWeights);
    const cv::Mat gradMag = computeGradientMagnitude(gray, gaussianWeights);

    // Convert the initial snake points to floating-point for evolution
    std::vector<cv::Point2f> pointsIn = convertToFloatPoints(m_snakePoints);
    std::vector<cv::Point2f> pointsOut(pointsIn.size());
    const auto contourUpdateStart = std::chrono::high_resolution_clock::now();
    double visualizationTime = 0.0;
    int stableChecks = 0;
    int convergenceIteration = 0;
    // Main iterative evolution loop
    for (int iter = 0; iter < maxIterations; ++iter)
    {
        bool resampled = false;
        if (iter > 0 && iter % m_resampleInterval == 0 &&
            pointsIn.size() > RESAMPLE_POINT_THRESHOLD)
        {
            pointsIn = resampleClosedContour(pointsIn, m_resampleSpacing);
            pointsOut.resize(pointsIn.size());
            ++resamplingCount;
            resampled = true;
        }

        const int n = static_cast<int>(pointsIn.size());
        if (n < SnakeConstants::MIN_CONTOUR_POINTS)
        {
            break;
        }

        // Compute the centroid of the current contour for balloon force direction
        cv::Point2f centroid(0.0f, 0.0f);
        for (const cv::Point2f &point : pointsIn)
        {
            centroid.x += point.x;
            centroid.y += point.y;
        }
        centroid.x /= static_cast<float>(n);
        centroid.y /= static_cast<float>(n);

        float totalMovement = 0.0f;
        float maxMovement = 0.0f;

        // Iterate over each point in the contour to compute energy and update positions
        for (int i = 0; i < n; ++i)
        {
            const CpuPointUpdate update = evolveCpuPoint(
                i, pointsIn, gradMag, centroid,
                m_alpha, m_beta, m_gamma, m_balloonWeight, m_windowRadius);
            pointsOut[i] = update.point;
            totalMovement += update.movement;
            maxMovement = std::max(maxMovement, update.movement);
        }

        pointsIn.swap(pointsOut);

        if (resampled)
        {
            stableChecks = 0;
        }

        const float meanMovement = totalMovement / n;
        const bool movementStable =
            meanMovement <= meanMovementThreshold &&
            maxMovement <= maxMovementThreshold;
        stableChecks = movementStable ? stableChecks + 1 : 0;
        const bool converged = stableChecks >= stableChecksRequired;

        // Check convergence each iteration; visualize and report at checkpoints.
        const bool reportIteration =
            ((iter + 1) % m_resampleInterval == 0) ||
            (iter == maxIterations - 1);
        if (reportIteration || converged)
        {
            const auto visualizationStart =
                std::chrono::high_resolution_clock::now();
            const bool progressWindowOpen =
                visualizeProgress(pointsIn, iter + 1);
            visualizationTime += std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() -
                visualizationStart).count();
            if (!progressWindowOpen)
                break;
        }
        if (converged)
        {
            convergenceIteration = iter + 1;
            break;
        }
    }

    // Convert the final floating-point contour back to integer pixel coordinates
    m_snakePoints = convertToIntegerPoints(pointsIn);
    // End timing the evolution phase
    const auto contourUpdateEnd = std::chrono::high_resolution_clock::now();
    const double setupTime = std::chrono::duration<double, std::milli>(
        contourUpdateStart - setupStart).count();
    const double contourUpdateWallTime = std::chrono::duration<double, std::milli>(
        contourUpdateEnd - contourUpdateStart).count();
    const double contourUpdateTime =
        std::max(0.0, contourUpdateWallTime - visualizationTime);
    m_lastContourUpdateTimeMilliseconds = contourUpdateTime;

    printRunSummary("CPU", resamplingCount, m_snakePoints.size(),
                    setupTime, contourUpdateTime, visualizationTime,
                    contourUpdateWallTime, convergenceIteration,
                    maxIterations);
}
