package org.example;

import java.io.File;

import org.datavec.image.loader.CifarLoader;
import org.deeplearning4j.datasets.fetchers.DataSetType;
import org.deeplearning4j.datasets.iterator.impl.Cifar10DataSetIterator;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.GradientNormalization;
import org.deeplearning4j.nn.conf.WorkspaceMode;
import org.deeplearning4j.nn.conf.layers.ConvolutionLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.transferlearning.FineTuneConfiguration;
import org.deeplearning4j.nn.transferlearning.TransferLearning;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.evaluation.EvaluationAveraging;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Core standalone DL4J implementation for the CIFAR-10 native-resolution
 * experiment.
 *
 * <p>The public version retains the principal experimental operations:
 * loading an ImageNet-pretrained Darknet19 model, replacing the
 * classification head, fine-tuning at 32 x 32 input resolution,
 * reporting per-epoch training/evaluation time and classification
 * metrics, calculating train/test loss, and saving the trained model.</p>
 *
 * <pre>
 * java ... org.example.DarkNetCIFAR10NativeResolutionCore \
 *     /path/to/darknet19-imagenet.zip \
 *     /path/to/cifar10-native-resolution.zip \
 *     30
 * </pre>
 */
public final class DarkNetCIFAR10NativeResolutionCore {

    private static final Logger LOG =
            LoggerFactory.getLogger(
                    DarkNetCIFAR10NativeResolutionCore.class);

    private static final int HEIGHT = 32;
    private static final int WIDTH = 32;
    private static final int NUM_CLASSES = CifarLoader.NUM_LABELS;
    private static final int BATCH_SIZE = 64;
    private static final int DEFAULT_EPOCHS = 30;

    private static final long SEED = 123L;
    private static final double LEARNING_RATE = 1.0e-4;
    private static final double L2 = 1.0e-5;

    private DarkNetCIFAR10NativeResolutionCore() {
        // Utility class
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            throw new IllegalArgumentException(
                    "Usage: <pretrained-model.zip> <output-model.zip> [epochs]");
        }

        File pretrainedModelFile =
                requireFile(args[0], "pretrained model");
        File outputModelFile = new File(args[1]);
        int epochs = args.length >= 3
                ? parsePositiveInteger(args[2], "epochs")
                : DEFAULT_EPOCHS;

        Cifar10DataSetIterator trainIterator =
                new Cifar10DataSetIterator(
                        BATCH_SIZE,
                        new int[] {HEIGHT, WIDTH},
                        DataSetType.TRAIN,
                        null,
                        SEED);

        Cifar10DataSetIterator testIterator =
                new Cifar10DataSetIterator(
                        BATCH_SIZE,
                        new int[] {HEIGHT, WIDTH},
                        DataSetType.TEST,
                        null,
                        SEED);

        ComputationGraph pretrainedModel =
                ModelSerializer.restoreComputationGraph(
                        pretrainedModelFile);

        ComputationGraph model =
                buildCifar10Model(pretrainedModel);
        model.setListeners(new ScoreIterationListener(10));

        LOG.info("Adapted model summary:\n{}", model.summary());

        trainAndEvaluate(
                model,
                trainIterator,
                testIterator,
                epochs);

        ensureParentDirectory(outputModelFile);
        ModelSerializer.writeModel(
                model,
                outputModelFile,
                true);

        LOG.info(
                "Saved trained model to {}",
                outputModelFile.getAbsolutePath());
    }

    /**
     * Replaces the original ImageNet head with a 10-class softmax layer.
     * The original draft used the 32 x 32 CIFAR-10 input directly.
     */
    private static ComputationGraph buildCifar10Model(
            ComputationGraph pretrainedModel) {

        FineTuneConfiguration fineTuneConfiguration =
                new FineTuneConfiguration.Builder()
                        .seed(SEED)
                        .optimizationAlgo(
                                OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
                        .gradientNormalization(
                                GradientNormalization.None)
                        .updater(
                                new Adam.Builder()
                                        .learningRate(LEARNING_RATE)
                                        .build())
                        .l2(L2)
                        .activation(Activation.RELU)
                        .trainingWorkspaceMode(
                                WorkspaceMode.ENABLED)
                        .inferenceWorkspaceMode(
                                WorkspaceMode.ENABLED)
                        .cudnnAlgoMode(
                                ConvolutionLayer.AlgoMode.PREFER_FASTEST)
                        .build();

        return new TransferLearning.GraphBuilder(pretrainedModel)
                .fineTuneConfiguration(fineTuneConfiguration)
                .removeVertexKeepConnections("fc1000")
                .removeVertexKeepConnections("loss")
                .removeVertexKeepConnections("softmax")
                .addLayer(
                        "cifar10_output",
                        new OutputLayer.Builder(
                                LossFunctions.LossFunction
                                        .NEGATIVELOGLIKELIHOOD)
                                .nIn(1000)
                                .nOut(NUM_CLASSES)
                                .activation(Activation.SOFTMAX)
                                .build(),
                        "globalpooling")
                .setOutputs("cifar10_output")
                .build();
    }

    private static void trainAndEvaluate(
            ComputationGraph model,
            Cifar10DataSetIterator trainIterator,
            Cifar10DataSetIterator testIterator,
            int epochs) {

        for (int epoch = 1; epoch <= epochs; epoch++) {
            trainIterator.reset();

            long trainingStart = System.nanoTime();
            model.fit(trainIterator);
            double trainingSeconds =
                    elapsedSeconds(trainingStart);

            LossSummary trainingLoss =
                    calculateAverageLoss(model, trainIterator);

            testIterator.reset();

            long evaluationStart = System.nanoTime();
            Evaluation evaluation =
                    model.evaluate(testIterator);
            double evaluationSeconds =
                    elapsedSeconds(evaluationStart);

            LossSummary testLoss =
                    calculateAverageLoss(model, testIterator);

            double evaluationThroughput =
                    testLoss.examples / evaluationSeconds;
            double averageBatchLatencyMilliseconds =
                    evaluationSeconds * 1000.0
                            / Math.max(testLoss.batches, 1L);

            LOG.info(
                    "Epoch {}/{} | train={} s | train loss={} "
                            + "| eval={} s | eval throughput={} img/s "
                            + "| avg. batch latency={} ms | test loss={} "
                            + "| accuracy={} | macro-precision={} "
                            + "| macro-recall={} | macro-F1={}",
                    epoch,
                    epochs,
                    formatTime(trainingSeconds),
                    formatLoss(trainingLoss.averageLoss),
                    formatTime(evaluationSeconds),
                    formatTime(evaluationThroughput),
                    formatTime(averageBatchLatencyMilliseconds),
                    formatLoss(testLoss.averageLoss),
                    formatMetric(evaluation.accuracy()),
                    formatMetric(
                            evaluation.precision(
                                    EvaluationAveraging.Macro)),
                    formatMetric(
                            evaluation.recall(
                                    EvaluationAveraging.Macro)),
                    formatMetric(
                            evaluation.f1(
                                    EvaluationAveraging.Macro)));
        }
    }

    /**
     * Calculates sample-weighted average model loss and also counts the
     * examples and batches used for throughput and latency reporting.
     */
    private static LossSummary calculateAverageLoss(
            ComputationGraph model,
            Cifar10DataSetIterator iterator) {

        iterator.reset();

        double weightedLoss = 0.0;
        long examples = 0L;
        long batches = 0L;

        while (iterator.hasNext()) {
            DataSet dataSet = iterator.next();
            int batchExamples = dataSet.numExamples();

            weightedLoss += model.score(dataSet) * batchExamples;
            examples += batchExamples;
            batches++;
        }

        iterator.reset();

        double averageLoss =
                examples == 0L
                        ? Double.NaN
                        : weightedLoss / examples;

        return new LossSummary(
                averageLoss,
                examples,
                batches);
    }

    private static double elapsedSeconds(long startNanos) {
        return (System.nanoTime() - startNanos)
                / 1_000_000_000.0;
    }

    private static int parsePositiveInteger(
            String value,
            String parameterName) {

        int parsed = Integer.parseInt(value);
        if (parsed <= 0) {
            throw new IllegalArgumentException(
                    parameterName + " must be positive.");
        }
        return parsed;
    }

    private static File requireFile(
            String path,
            String description) {

        File file = new File(path);
        if (!file.isFile()) {
            throw new IllegalArgumentException(
                    "Invalid " + description + ": "
                            + file.getAbsolutePath());
        }
        return file;
    }

    private static void ensureParentDirectory(File outputFile) {
        File parent =
                outputFile.getAbsoluteFile().getParentFile();

        if (parent != null
                && !parent.exists()
                && !parent.mkdirs()) {
            throw new IllegalStateException(
                    "Unable to create output directory: "
                            + parent.getAbsolutePath());
        }
    }

    private static String formatTime(double value) {
        return String.format("%.2f", value);
    }

    private static String formatMetric(double value) {
        return String.format("%.4f", value);
    }

    private static String formatLoss(double value) {
        return String.format("%.6f", value);
    }

    private static final class LossSummary {
        private final double averageLoss;
        private final long examples;
        private final long batches;

        private LossSummary(
                double averageLoss,
                long examples,
                long batches) {

            this.averageLoss = averageLoss;
            this.examples = examples;
            this.batches = batches;
        }
    }
}
