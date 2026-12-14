#include "contour_selector.hpp"
#include "snake_CPU.hpp"
#ifndef NO_GPU
#include "snake_GPU.hpp"
#endif
#include "snake_constants.hpp"
#include "snake_options.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <cstdlib>

namespace
{
    // Helper function to parse a double option from command line arguments
    bool parseOptionDouble(int argc, char **argv, int &i,
                           const char *name, double &value)
    {
        if (i + 1 >= argc)
        {
            std::cerr << "Error: " << name << " requires a value.\n";
            return false;
        }
        char *end = nullptr;
        value = std::strtod(argv[++i], &end);
        if (end == argv[i] || *end != '\0')
        {
            std::cerr << "Error: Invalid value for " << name << ".\n";
            return false;
        }
        return true;
    }
    // Helper function to parse an integer option from command line arguments
    bool parseOptionInt(int argc, char **argv, int &i,
                        const char *name, int &value)
    {
        if (i + 1 >= argc)
        {
            std::cerr << "Error: " << name << " requires a value.\n";
            return false;
        }
        char *end = nullptr;
        long parsed = std::strtol(argv[++i], &end, 10);
        if (end == argv[i] || *end != '\0')
        {
            std::cerr << "Error: Invalid value for " << name << ".\n";
            return false;
        }
        value = static_cast<int>(parsed);
        return true;
    }

    cv::Mat makeBgrPreview(const cv::Mat &image)
    {
        cv::Mat preview;
        if (image.channels() == 1)
            cv::cvtColor(image, preview, cv::COLOR_GRAY2BGR);
        else if (image.channels() == 4)
            cv::cvtColor(image, preview, cv::COLOR_BGRA2BGR);
        else
            preview = image.clone();
        return preview;
    }

    struct SnakeResultActions
    {
        bool runAgain = false;
        bool useCurrent = false;
        int imageHeight = 0;
        int imageWidth = 0;
        int buttonHeight = 0;
    };

    void onSnakeResultMouse(int event, int x, int y, int,
                            void *userData)
    {
        if (event != cv::EVENT_LBUTTONDOWN)
        {
            return;
        }

        SnakeResultActions *actions =
            static_cast<SnakeResultActions *>(userData);
        if (x < 0 || x >= actions->imageWidth ||
            y < actions->imageHeight)
        {
            return;
        }

        if (y < actions->imageHeight + actions->buttonHeight)
        {
            actions->runAgain = true;
        }
        else
        {
            actions->useCurrent = true;
        }
    }

    cv::Mat makeSnakeResultDisplay(const cv::Mat &image,
                                   const std::vector<cv::Point> &points,
                                   int buttonHeight)
    {
        cv::Mat result = makeBgrPreview(image);

        if (points.size() > 1)
        {
            for (size_t i = 0; i < points.size(); ++i)
            {
                cv::line(result, points[i], points[(i + 1) % points.size()],
                         cv::Scalar(0, 255, 0), 2);
                cv::circle(result, points[i], 2,
                           cv::Scalar(0, 0, 255), -1);
            }
        }
        cv::putText(result, "Run again to adjust parameters, or use this result",
                    cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);
        cv::putText(result, "Press Esc to exit", cv::Point(12, 54),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);

        const int buttonBarHeight = 2 * buttonHeight;
        cv::Mat display(result.rows + buttonBarHeight, result.cols,
                        result.type(), cv::Scalar::all(32));
        result.copyTo(display(cv::Rect(0, 0, result.cols, result.rows)));
        cv::rectangle(display,
                      cv::Point(0, result.rows),
                      cv::Point(display.cols - 1,
                                result.rows + buttonHeight - 1),
                      cv::Scalar(50, 120, 50), cv::FILLED);
        cv::rectangle(display,
                      cv::Point(0, result.rows + buttonHeight),
                      cv::Point(display.cols - 1, display.rows - 1),
                      cv::Scalar(80, 80, 150), cv::FILLED);
        cv::putText(display, "Adjust & Run Again",
                    cv::Point(12, result.rows + 38),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(255, 255, 255), 2);
        cv::putText(display, "Use Current",
                    cv::Point(12, result.rows + buttonHeight + 38),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(255, 255, 255), 2);
        return display;
    }

    bool showSnakeResult(const cv::Mat &image,
                         const std::vector<cv::Point> &points)
    {
        const std::string resultWindow = "Active Contour Result";
        const int buttonHeight = 60;
        SnakeResultActions actions;
        actions.imageHeight = image.rows;
        actions.imageWidth = image.cols;
        actions.buttonHeight = buttonHeight;
        const cv::Mat display =
            makeSnakeResultDisplay(image, points, buttonHeight);

        cv::namedWindow(resultWindow, cv::WINDOW_AUTOSIZE);
        cv::setMouseCallback(resultWindow, onSnakeResultMouse, &actions);
        bool windowWasVisible = false;
        while (true)
        {
            if (windowWasVisible &&
                cv::getWindowProperty(
                    resultWindow, cv::WND_PROP_VISIBLE) <= 0.0)
            {
                return false;
            }
            cv::imshow(resultWindow, display);
            const int key = cv::waitKey(30);
            const double windowVisibility =
                cv::getWindowProperty(resultWindow, cv::WND_PROP_VISIBLE);
            windowWasVisible = windowWasVisible || windowVisibility > 0.0;
            const bool windowClosed =
                windowWasVisible && windowVisibility <= 0.0;
            if (key == 27 || windowClosed)
            {
                if (windowVisibility > 0.0)
                    cv::destroyWindow(resultWindow);
                return false;
            }

            if (actions.runAgain || key == 'r' || key == 'R')
            {
                cv::destroyWindow(resultWindow);
                return true;
            }
            if (actions.useCurrent)
            {
                cv::destroyWindow(resultWindow);
                return false;
            }
        }
    }

    void printUsage()
    {
        std::cout
            << "Usage: snake_app [--image <path>] [--mode <cpu|gpu|both>] "
               "[options]\n"
            << "  --image <path>       Input image (default: ./data/Lena.bmp)\n"
            << "  --mode <mode>        cpu, gpu, or both (default: both)\n"
            << "  --alpha <value>\n"
            << "  --beta <value>\n"
            << "  --gamma <value>\n"
            << "  --balloon <value>\n"
            << "  --window-radius <1-3>\n"
            << "  --resample-interval <iterations>\n"
            << "  --resample-spacing <pixels>\n"
            << "  Periodic resampling is always enabled\n"
            << "  --initial-spacing <pixels>\n"
            << "  --gaussian-sigma <value>\n"
            << "  --convergence-mean-threshold <pixels>\n"
            << "  --convergence-max-threshold <pixels>\n"
            << "  --convergence-stable-checks <count>\n"
            << "  --iterations <count>\n";
    }

    enum class ArgumentParseResult
    {
        Success,
        HelpRequested,
        Error
    };

    enum class OptionParseResult
    {
        NotAnOption,
        Parsed,
        Error
    };

    OptionParseResult parseFloatingOption(
        int argc, char **argv, int &index, const std::string &arg,
        SnakeOptions &options)
    {
        double *doubleTarget = nullptr;
        float *floatTarget = nullptr;
        if (arg == "--alpha")
            doubleTarget = &options.alpha;
        else if (arg == "--beta")
            doubleTarget = &options.beta;
        else if (arg == "--gamma")
            doubleTarget = &options.gamma;
        else if (arg == "--balloon")
            doubleTarget = &options.balloonWeight;
        else if (arg == "--gaussian-sigma")
            floatTarget = &options.gaussianSigma;
        else if (arg == "--resample-spacing")
            floatTarget = &options.resampleSpacing;
        else if (arg == "--initial-spacing")
            floatTarget = &options.initialResampleSpacing;
        else if (arg == "--convergence-mean-threshold")
            floatTarget = &options.convergenceMeanMovementThreshold;
        else if (arg == "--convergence-max-threshold")
            floatTarget = &options.convergenceMaxMovementThreshold;
        else
            return OptionParseResult::NotAnOption;

        double value = 0.0;
        if (!parseOptionDouble(argc, argv, index, arg.c_str(), value))
            return OptionParseResult::Error;
        if (doubleTarget)
            *doubleTarget = value;
        else
            *floatTarget = static_cast<float>(value);
        return OptionParseResult::Parsed;
    }

    OptionParseResult parseIntegerOption(
        int argc, char **argv, int &index, const std::string &arg,
        SnakeOptions &options)
    {
        int *target = nullptr;
        if (arg == "--window-radius")
            target = &options.windowRadius;
        else if (arg == "--resample-interval")
            target = &options.resampleInterval;
        else if (arg == "--iterations")
            target = &options.maxIterations;
        else if (arg == "--convergence-stable-checks")
            target = &options.convergenceStableChecks;
        else
            return OptionParseResult::NotAnOption;

        int value = 0;
        if (!parseOptionInt(argc, argv, index, arg.c_str(), value))
            return OptionParseResult::Error;
        *target = value;
        return OptionParseResult::Parsed;
    }
    /**
     * @brief Parses the configuration options.
     * @param argc Number of command line arguments.
     * @param argv Array of command line arguments.
     * @param index Reference to the current argument index.
     * @param arg The current argument string.
     * @param options Reference to the snake options.
     * @return Result of the option parsing.
     */
    OptionParseResult parseConfigurationOption(
        int argc, char **argv, int &index, const std::string &arg,
        SnakeOptions &options)
    {
        const OptionParseResult floatingResult =
            parseFloatingOption(argc, argv, index, arg, options);
        if (floatingResult != OptionParseResult::NotAnOption)
            return floatingResult;
        return parseIntegerOption(argc, argv, index, arg, options);
    }
    ArgumentParseResult parseCommandLine(
        int argc, char **argv, std::string &imagePath,
        std::string &mode, bool &modeProvided,
        SnakeOptions &options)
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--help")
            {
                printUsage();
                return ArgumentParseResult::HelpRequested;
            }
            if (arg == "--image")
            {
                if (i + 1 >= argc)
                {
                    std::cerr << "Error: --image requires a path.\n";
                    return ArgumentParseResult::Error;
                }
                imagePath = argv[++i];
                continue;
            }
            if (arg == "--mode")
            {
                if (i + 1 >= argc)
                {
                    std::cerr << "Error: --mode requires cpu, gpu, or both.\n";
                    return ArgumentParseResult::Error;
                }
                mode = argv[++i];
                modeProvided = true;
                continue;
            }
            const OptionParseResult optionResult =
                parseConfigurationOption(argc, argv, i, arg, options);
            if (optionResult == OptionParseResult::Error)
                return ArgumentParseResult::Error;
            if (optionResult == OptionParseResult::Parsed)
                continue;
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            return ArgumentParseResult::Error;
        }
        return ArgumentParseResult::Success;
    }

    struct ExecutionMode
    {
        bool runCPU = false;
        bool runGPU = false;
        bool runBoth = false;
    };
    /**
     * @brief Validates execution mode
     * @param mode The execution mode string
     * @param executionMode stores the parsed execution mode. Options are CPU, GPU, or Both.
     * @return True if the mode is valid, false otherwise
     */
    bool resolveExecutionMode(const std::string &mode,
                              ExecutionMode &executionMode)
    {
        executionMode.runBoth =
            mode == "both" || mode == "BOTH";
        executionMode.runCPU =
            executionMode.runBoth || mode == "cpu" || mode == "CPU";
        executionMode.runGPU =
            executionMode.runBoth || mode == "gpu" || mode == "GPU";
        if (executionMode.runCPU || executionMode.runGPU)
            return true;

        std::cerr << "Error: Execution mode must be cpu, gpu, or both.\n";
        return false;
    }
    /**
     * @brief Validates user-provided snake options against defined constraints.
     * @param options Options to validate
     * @return True if the options are valid, false otherwise
     */
    bool validateOptions(const SnakeOptions &options)
    {
        if (options.windowRadius < SnakeConstants::WINDOW_RADIUS_MIN ||
            options.windowRadius > SnakeConstants::WINDOW_RADIUS_MAX)
        {
            std::cerr << "Error: --window-radius must be between 1 and 3.\n";
            return false;
        }
        if (options.resampleInterval <= 0 ||
            options.resampleSpacing <= 0.0f ||
            !std::isfinite(options.initialResampleSpacing) ||
            options.initialResampleSpacing <= 0.0f ||
            options.gaussianSigma <= 0.0f ||
            options.maxIterations <= 0 ||
            !std::isfinite(options.convergenceMeanMovementThreshold) ||
            options.convergenceMeanMovementThreshold < 0.0f ||
            !std::isfinite(options.convergenceMaxMovementThreshold) ||
            options.convergenceMaxMovementThreshold < 0.0f ||
            options.convergenceStableChecks <= 0)
        {
            std::cerr << "Error: Iterations and stable checks must be positive; "
                         "spacing and Gaussian values must be positive; movement "
                         "thresholds must be finite and nonnegative.\n";
            return false;
        }
        return true;
    }
    /**
     * @brief Loads an image from the specified path into a cv::Mat object.
     * @param imagePath Path to the image file
     * @param image Output cv::Mat object to hold the loaded image
     * @return True if the image was successfully loaded, false otherwise
     */
    bool loadImage(const std::string &imagePath, cv::Mat &image)
    {
        //load the image
        image = cv::imread(imagePath);
        if (!image.empty())
            return true;

        std::cerr << "Error: Could not load image at '" << imagePath << "'\n";
        return false;
    }

    struct SnakeRunResult
    {
        std::vector<cv::Point> points;
        double contourUpdateMilliseconds = 0.0;
        bool progressWindowClosed = false;
    };

    /**
     * @brief Runs the snake algorithm on the specified image with the given initial points and options.
     * @param image Input image for snake processing
     * @param initialPoints Initial points for the snake
     * @param options Snake options to use for processing
     * @return Result of the snake algorithm run
     */
    template <typename SnakeType>
    SnakeRunResult runSnake(const cv::Mat &image,
                            const std::vector<cv::Point> &initialPoints,
                            const SnakeOptions &options)
    {
        // Create and initialize the snake with the provided options
        SnakeType snake(
            options.alpha, options.beta, options.gamma,
            options.balloonWeight, options.windowRadius,
            options.resampleInterval, options.resampleSpacing,
            options.initialResampleSpacing, options.gaussianSigma);
        snake.initialize(image, initialPoints);
        snake.run(options.maxIterations,
                  options.convergenceMeanMovementThreshold,
                  options.convergenceMaxMovementThreshold,
                  options.convergenceStableChecks);

        SnakeRunResult result;
        result.contourUpdateMilliseconds =
            snake.getLastContourUpdateTimeMilliseconds();
        result.points = snake.getPoints();
        result.progressWindowClosed = snake.wasProgressWindowClosed();
        return result;
    }

    struct SnakeRunResults
    {
        SnakeRunResult cpu;
        SnakeRunResult gpu;
    };

    void printSnakeParameters(const SnakeOptions &options)
    {
        std::ostringstream output;
        output << std::setprecision(8)
               << "Snake parameters:\n"
               << "  alpha: " << options.alpha << '\n'
               << "  beta: " << options.beta << '\n'
               << "  gamma: " << options.gamma << '\n'
               << "  balloon weight: " << options.balloonWeight << '\n'
               << "  window radius: " << options.windowRadius << '\n'
               << "  periodic resampling: on\n"
               << "  resample interval: " << options.resampleInterval << '\n'
               << "  resample spacing: " << options.resampleSpacing << '\n'
               << "  initial resample spacing: "
               << options.initialResampleSpacing << '\n'
               << "  Gaussian sigma: " << options.gaussianSigma << '\n'
               << "  maximum iterations: " << options.maxIterations << '\n'
               << "  mean movement threshold: "
               << options.convergenceMeanMovementThreshold << '\n'
               << "  maximum movement threshold: "
               << options.convergenceMaxMovementThreshold << '\n'
               << "  stable checks required: "
               << options.convergenceStableChecks << '\n';
        std::cout << output.str();
    }

    /**
     * @brief Runs the snake algorithm on the selected execution modes (CPU, GPU, or both).
     * @param image Input image for snake processing
     * @param initialPoints Initial points for the snake
     * @param options Snake options to use for processing
     * @param executionMode Execution mode specifying CPU, GPU, or both
     * @return Results of the snake algorithm runs
     */
    SnakeRunResults runSelectedSnakes(
        const cv::Mat &image, const std::vector<cv::Point> &initialPoints,
        const SnakeOptions &options, const ExecutionMode &executionMode)
    {
        printSnakeParameters(options);

        // used to store results for CPU and GPU runs
        SnakeRunResults results;
        if (executionMode.runCPU) // Run the snake algorithm on CPU
        {
            results.cpu = runSnake<Snake_CPU>(image, initialPoints, options);
            if (results.cpu.progressWindowClosed)
                return results;
        }
#ifndef NO_GPU
        if (executionMode.runGPU) // Run the snake algorithm on GPU
            results.gpu = runSnake<Snake_GPU>(image, initialPoints, options);
#endif
        return results; // return the results of the runs
    }

    void printRunComparison(const SnakeRunResults &results)
    {
        std::cout << std::fixed << std::setprecision(2)
                  << "Contour update wall-time comparison "
                     "(setup and visualization excluded):\n"
                  << "  CPU: " << results.cpu.contourUpdateMilliseconds
                  << " ms\n"
                  << "  GPU: " << results.gpu.contourUpdateMilliseconds
                  << " ms\n";
        if (results.gpu.contourUpdateMilliseconds > 0.0)
        {
            std::cout << "  GPU speedup (CPU/GPU contour time): "
                      << results.cpu.contourUpdateMilliseconds /
                             results.gpu.contourUpdateMilliseconds
                      << "x\n";
        }
    }
    /**
     * @brief Runs interactive sessions for selecting contours and running snakes.
     * @param image Input image for snake processing
     * @param options Snake options to use for processing
     * @param executionMode Execution mode specifying CPU, GPU, or both
     */
    void runInteractiveSessions(
        cv::Mat &image, SnakeOptions &options,
        const ExecutionMode &executionMode)
    {
        // Create countour selector and vector to hold initial points
        ContourSelector selector;
        std::vector<cv::Point> initialPoints;
        while (true)
        {
            // must select at least 3 points to form a valid contour
            if (!selector.selectPoints(image, initialPoints, options))
            {
                std::cout << "Selection canceled.\n";
                return;
            }
            
            const SnakeRunResults results = runSelectedSnakes(
                image, initialPoints, options, executionMode);
            if (results.cpu.progressWindowClosed ||
                results.gpu.progressWindowClosed)
            {
                return;
            }
            // Print run comparison if both CPU and GPU were executed
            if (executionMode.runBoth)
                printRunComparison(results);

            const std::vector<cv::Point> &resultPoints =
                executionMode.runGPU ? results.gpu.points : results.cpu.points;
            cv::destroyWindow("Active Contour Evolution");
            if (!showSnakeResult(image, resultPoints))
                return;
        }
    }
}
// Main to run the snake application
int main(int argc, char **argv)
{   
    std::string imagePath = "./data/Lena.bmp";
    std::string mode = "both";
    bool modeProvided = false;
    SnakeOptions options;
    const ArgumentParseResult parseResult =
        parseCommandLine(argc, argv, imagePath, mode, modeProvided, options);
    // Handle command line parsing results. User has
    // requested help or an error occurred.
    if (parseResult == ArgumentParseResult::HelpRequested)
        return 0;
    if (parseResult == ArgumentParseResult::Error)
        return -1;
    // Validate and resolve execution mode
    ExecutionMode executionMode;
    if (!resolveExecutionMode(mode, executionMode))
        return -1;

#ifdef NO_GPU
    if (executionMode.runGPU)
    {
        if (modeProvided)
        {
            std::cerr
                << "Error: This executable was built without CUDA/GPU support.\n";
            return -1;
        }
        std::cerr << "Warning: GPU support is unavailable; running CPU only.\n";
        executionMode.runGPU = false;
        executionMode.runBoth = false;
    }
#endif
    // Validate options
    if (!validateOptions(options))
        return -1;

    cv::Mat image;
    // load image
    if (!loadImage(imagePath, image))
        return -1;

    runInteractiveSessions(image, options, executionMode);
    return 0;
}
