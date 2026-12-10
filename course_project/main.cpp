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
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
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

#ifndef NO_GPU
    struct FFTPreviewActions
    {
        bool runFFT = false;
        bool useCurrent = false;
        int buttonTop = 0;
        int buttonSplit = 0;
        int buttonRight = 0;
    };

    struct FFTPreviewControls
    {
        int frequencySigmaHundredths = 0;
        int sharpenStrengthTenths = 0;
        int buttonBarHeight = 0;
        int runButtonRight = 0;
    };

    void onFFTPreviewMouse(int event, int x, int y, int,
                           void *userData)
    {
        if (event != cv::EVENT_LBUTTONDOWN)
        {
            return;
        }

        FFTPreviewActions *actions =
            static_cast<FFTPreviewActions *>(userData);
        if (y < actions->buttonTop || x < 0 ||
            x >= actions->buttonRight)
        {
            return;
        }

        if (x < actions->buttonSplit)
        {
            actions->runFFT = true;
        }
        else
        {
            actions->useCurrent = true;
        }
    }

    void drawFFTPreview(const cv::Mat &image,
                        const cv::Mat &latestFFTImage,
                        FFTPreviewControls &controls,
                        FFTPreviewActions &actions,
                        const std::string &windowName)
    {
        const cv::Mat &source =
            latestFFTImage.empty() ? image : latestFFTImage;
        cv::Mat preview = makeBgrPreview(source);
        cv::Mat display(preview.rows + controls.buttonBarHeight,
                        preview.cols, preview.type(), cv::Scalar::all(32));
        preview.copyTo(display(cv::Rect(0, 0, preview.cols, preview.rows)));

        const int buttonY = preview.rows;
        actions.buttonTop = buttonY;
        cv::rectangle(display, cv::Point(0, buttonY),
                      cv::Point(controls.runButtonRight, display.rows - 1),
                      cv::Scalar(50, 120, 50), cv::FILLED);
        cv::rectangle(display, cv::Point(controls.runButtonRight, buttonY),
                      cv::Point(display.cols - 1, display.rows - 1),
                      cv::Scalar(80, 80, 150), cv::FILLED);

        const std::string runLabel = "Run FFT";
        const std::string useLabel = "Use Current";
        int baseline = 0;
        const cv::Size runText = cv::getTextSize(
            runLabel, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
        const cv::Size useText = cv::getTextSize(
            useLabel, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
        cv::putText(display, runLabel,
                    cv::Point(std::max(0, (controls.runButtonRight -
                                               runText.width) / 2),
                              buttonY +
                                  (controls.buttonBarHeight +
                                   runText.height) / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(255, 255, 255), 2);
        cv::putText(display, useLabel,
                    cv::Point(controls.runButtonRight +
                                  std::max(0, (display.cols -
                                               controls.runButtonRight -
                                               useText.width) / 2),
                              buttonY +
                                  (controls.buttonBarHeight +
                                   useText.height) / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(255, 255, 255), 2);

        std::ostringstream settings;
        settings << std::fixed << std::setprecision(2)
                 << "Sigma: "
                 << std::max(1, controls.frequencySigmaHundredths) / 100.0f
                 << "  Strength: "
                 << controls.sharpenStrengthTenths / 10.0f;
        cv::putText(display, settings.str(), cv::Point(12, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    cv::Scalar(0, 255, 255), 2);
        cv::imshow(windowName, display);
    }
    /**
     * @brief Configures FFT sharpening parameters through GUI preview.
     *
     * @param image Input image to be sharpened
     * @return True if the user accepted the current settings, false if canceled
     */
    bool configureFFTSharpening(cv::Mat &image)
    {
        FFTPreviewControls controls;
        controls.frequencySigmaHundredths = static_cast<int>(
            SnakeConstants::DEFAULT_FFT_FREQUENCY_SIGMA * 100.0f);
        controls.sharpenStrengthTenths = static_cast<int>(
            SnakeConstants::DEFAULT_FFT_SHARPEN_STRENGTH * 10.0f);
        controls.buttonBarHeight = 64;
        controls.runButtonRight = image.cols / 2;
        const std::string previewWindow = "GPU FFT Sharpening Preview";
        FFTPreviewActions actions;
        actions.buttonSplit = controls.runButtonRight;
        actions.buttonRight = image.cols;
        cv::Mat currentImage = image.clone();
        cv::Mat latestFFTImage;
        // Create the preview window and trackbars for parameter adjustment
        cv::namedWindow(previewWindow, cv::WINDOW_AUTOSIZE);
        cv::createTrackbar("Frequency sigma x 0.01", previewWindow,
                           &controls.frequencySigmaHundredths, 200);
        cv::createTrackbar("Sharpen strength x 0.1", previewWindow,
                           &controls.sharpenStrengthTenths, 1000);
        cv::setMouseCallback(previewWindow, onFFTPreviewMouse, &actions);

        std::cout << "Adjust the FFT controls, click Run FFT to preview, "
                     "and click Use Current when satisfied. Press Esc to cancel.\n";
        while (true)
        {
            // Draw the current preview with the latest FFT result or original image
            drawFFTPreview(image, latestFFTImage, controls, actions,
                           previewWindow);
            const int key = cv::waitKey(30);
            if (actions.runFFT)
            {
                actions.runFFT = false;
                latestFFTImage = Snake_GPU::sharpenImageFFT(
                    image,
                    std::max(1, controls.frequencySigmaHundredths) / 100.0f,
                    controls.sharpenStrengthTenths / 10.0f);
                if (latestFFTImage.empty())
                {
                    throw std::runtime_error(
                        "GPU FFT image sharpening returned an empty image.");
                }
            }
            if (actions.useCurrent || key == 13 || key == 10)
            {
                currentImage = latestFFTImage.empty()
                                   ? image.clone()
                                   : latestFFTImage;
                break;
            }
            if (key == 27)
            {
                // User pressed Esc to cancel
                cv::destroyWindow(previewWindow);
                return false;
            }
        }

        cv::destroyWindow(previewWindow);
        image = currentImage;
        return true;
    }
#endif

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
        while (true)
        {
            cv::imshow(resultWindow, display);
            const int key = cv::waitKey(30);
            if (actions.runAgain || key == 'r' || key == 'R')
            {
                cv::destroyWindow(resultWindow);
                return true;
            }
            if (actions.useCurrent || key == 27)
            {
                cv::destroyWindow(resultWindow);
                return false;
            }
        }
    }

    void printUsage()
    {
        std::cout
            << "Usage: snake_app [image] [cpu|gpu|both] [options]\n"
            << "  --cpu, --gpu, --both\n"
            << "  --alpha <value>\n"
            << "  --beta <value>\n"
            << "  --gamma <value>\n"
            << "  --balloon <value>\n"
            << "  --window-radius <1-3>\n"
            << "  --resample-interval <iterations>\n"
            << "  --resample-spacing <pixels>\n"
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
    /**
     * @brief Parses the command line arguments and initializes the application.
     * @param argc Number of command line arguments.
     * @param argv Array of command line arguments.
     * @param imagePath Reference to the string storing the image path.
     * @param mode Reference to the string storing the execution mode.
     * @param options Reference to the snake options.
     * @return Result of the command line parsing.
     */
    ArgumentParseResult parseCommandLine(
        int argc, char **argv, std::string &imagePath,
        std::string &mode, SnakeOptions &options)
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--help")
            {
                printUsage();
                return ArgumentParseResult::HelpRequested;
            }

            const OptionParseResult optionResult =
                parseConfigurationOption(argc, argv, i, arg, options);
            if (optionResult == OptionParseResult::Error)
                return ArgumentParseResult::Error;
            if (optionResult == OptionParseResult::Parsed)
                continue;

            if (arg == "--cpu" || arg == "--gpu" || arg == "--both" ||
                arg == "cpu" || arg == "CPU" ||
                arg == "gpu" || arg == "GPU" ||
                arg == "both" || arg == "BOTH")
            {
                mode = arg;
            }
            else if (imagePath.empty())
            {
                imagePath = arg;
            }
            else
            {
                std::cerr << "Error: Unknown argument '" << arg << "'\n";
                return ArgumentParseResult::Error;
            }
        }
        return ArgumentParseResult::Success;
    }
    /**
     * @brief Prompts the user to enter the path to the image file.
     * @param imagePath Reference to the string storing the image path.
     */
    void promptForImagePath(std::string &imagePath)
    {
        // If the image path is already provided, do not prompt again
        if (!imagePath.empty())
            return;

        std::cout << "Enter the path to the image file: ";
        std::getline(std::cin, imagePath);
        if (!imagePath.empty() && imagePath.front() == '"' &&
            imagePath.back() == '"')
        {
            imagePath = imagePath.substr(1, imagePath.size() - 2);
        }
    }

    void promptForMode(std::string &mode)
    {
        if (!mode.empty())
            return;

        std::cout << "Select execution mode (cpu / gpu / both) [default: gpu]: ";
        std::getline(std::cin, mode);
        if (mode.empty())
            mode = "gpu";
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
            mode == "both" || mode == "BOTH" || mode == "--both";
        executionMode.runCPU =
            executionMode.runBoth || mode == "cpu" || mode == "CPU" ||
            mode == "--cpu";
        executionMode.runGPU =
            executionMode.runBoth || mode == "gpu" || mode == "GPU" ||
            mode == "--gpu";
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
        double elapsedMilliseconds = 0.0;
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
        const auto runStart = std::chrono::high_resolution_clock::now();
        snake.run(options.maxIterations,
                  options.convergenceMeanMovementThreshold,
                  options.convergenceMaxMovementThreshold,
                  options.convergenceStableChecks);

        SnakeRunResult result;
        result.elapsedMilliseconds = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - runStart).count();
        result.points = snake.getPoints();
        return result;
    }

    struct SnakeRunResults
    {
        SnakeRunResult cpu;
        SnakeRunResult gpu;
    };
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
        // used to store results for CPU and GPU runs
        SnakeRunResults results;
        if (executionMode.runCPU) // Run the snake algorithm on CPU
            results.cpu = runSnake<Snake_CPU>(image, initialPoints, options);
#ifndef NO_GPU
        if (executionMode.runGPU) // Run the snake algorithm on GPU
            results.gpu = runSnake<Snake_GPU>(image, initialPoints, options);
#endif
        return results; // return the results of the runs
    }

    void printRunComparison(const SnakeRunResults &results)
    {
        std::cout << std::fixed << std::setprecision(2)
                  << "Run wall-time comparison (initialization excluded):\n"
                  << "  CPU: " << results.cpu.elapsedMilliseconds << " ms\n"
                  << "  GPU: " << results.gpu.elapsedMilliseconds << " ms\n";
        if (results.gpu.elapsedMilliseconds > 0.0)
        {
            std::cout << "  GPU speedup (CPU/GPU time): "
                      << results.cpu.elapsedMilliseconds /
                             results.gpu.elapsedMilliseconds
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
    // variables to hold command line arguments and execution options
    std::string imagePath;
    std::string mode;
    SnakeOptions options;
    const ArgumentParseResult parseResult =
        parseCommandLine(argc, argv, imagePath, mode, options);
    // Handle command line parsing results. User has
    // requested help or an error occurred.
    if (parseResult == ArgumentParseResult::HelpRequested)
        return 0;
    if (parseResult == ArgumentParseResult::Error)
        return -1;
    // Prompt for missing arguments
    promptForImagePath(imagePath);
    promptForMode(mode);

    // Validate and resolve execution mode
    ExecutionMode executionMode;
    if (!resolveExecutionMode(mode, executionMode))
        return -1;

#ifdef NO_GPU
    if (executionMode.runGPU)
    {
        std::cerr << "Error: This executable was built without CUDA/GPU support.\n";
        return -1;
    }
#endif
    // Validate options
    if (!validateOptions(options))
        return -1;

    cv::Mat image;
    // load image
    if (!loadImage(imagePath, image))
        return -1;

#ifndef NO_GPU
    // If GPU execution is requested, configure FFT sharpening
    if (executionMode.runGPU)
    {
        try
        {
            if (!configureFFTSharpening(image))
            {
                std::cout << "FFT option selection canceled.\n";
                return 0;
            }
        }
        catch (const std::exception &error)
        {
            std::cerr << "Error: FFT image sharpening failed: "
                      << error.what() << '\n';
            return -1;
        }
    }
#endif

    runInteractiveSessions(image, options, executionMode);
    return 0;
}
