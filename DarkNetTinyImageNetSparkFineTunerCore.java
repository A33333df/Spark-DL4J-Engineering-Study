package org.example;

import java.io.File;

import org.apache.spark.SparkConf;
import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.storage.StorageLevel;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.GradientNormalization;
import org.deeplearning4j.nn.conf.WorkspaceMode;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.transferlearning.FineTuneConfiguration;
import org.deeplearning4j.nn.transferlearning.TransferLearning;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.deeplearning4j.spark.impl.graph.SparkComputationGraph;
import org.deeplearning4j.spark.impl.paramavg.ParameterAveragingTrainingMaster;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.evaluation.EvaluationAveraging;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.learning.config.Adam;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Core implementation of the fully unfrozen Tiny-ImageNet fine-tuning
 * stage used in the Spark-DL4J workflow.
 *
 * <p>The input model is expected to be the checkpoint produced after
 * training the newly initialized 200-class classification head while
 * the pretrained Darknet19 backbone is frozen.</p>
 *
 * <p>To keep the public example focused on the distributed-learning
 * procedure, deployment-specific image ingestion is omitted. The
 * training and validation arguments therefore refer to Spark object
 * files containing preprocessed {@code DataSet} batches. Each image
 * should already have been resized to 224 x 224 and normalized using
 * the same procedure applied during training.</p>
 *
 * <pre>
 * spark-submit \
 *   --class org.example.DarkNetTinyImageNetSparkFineTunerCore \
 *   application.jar \
 *   /path/to/train-rdd \
 *   /path/to/validation-rdd \
 *   /path/to/stage1-model.zip \
 *   /path/to/best-model.zip \
 *   15 \
 *   5
 * </pre>
 */
public final class DarkNetTinyImageNetSparkFineTunerCore {

    private static final Logger LOG =
            LoggerFactory.getLogger(
                    DarkNetTinyImageNetSparkFineTunerCore.class);

    private static final int SOURCE_BATCH_SIZE = 32;
    private static final int WORKER_BATCH_SIZE = 8;
    private static final int AVERAGING_FREQUENCY = 5;
    private static final int WORKER_PREFETCH_BATCHES = 0;

    private static final int DEFAULT_MAX_EPOCHS = 15;
    private static final int DEFAULT_PATIENCE = 5;

    private static final long SEED = 123L;
    private static final double FINE_TUNING_LEARNING_RATE = 1.0e-5;
    private static final double L2 = 1.0e-5;
    private static final double MINIMUM_IMPROVEMENT = 1.0e-8;

    private DarkNetTinyImageNetSparkFineTunerCore() {
        // Utility class
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 4) {
            throw new IllegalArgumentException(
                    "Usage: <train-rdd-path> <validation-rdd-path> "
                            + "<stage1-model.zip> <best-model.zip> "
                            + "[max-epochs] [patience]");
        }

        String trainRddPath = args[0];
        String validationRddPath = args[1];
        File stageOneModelFile = requireFile(
                args[2],
                "stage-one model");
        File bestModelFile = new File(args[3]);

        int maxEpochs = args.length >= 5
                ? parsePositiveInteger(args[4], "max-epochs")
                : DEFAULT_MAX_EPOCHS;
        int patience = args.length >= 6
                ? parsePositiveInteger(args[5], "patience")
                : DEFAULT_PATIENCE;

        SparkConf sparkConf = createSparkConfiguration();

        try (JavaSparkContext sparkContext =
                     new JavaSparkContext(sparkConf)) {

            JavaRDD<DataSet> trainRdd =
                    sparkContext.<DataSet>objectFile(trainRddPath)
                            .persist(StorageLevel.MEMORY_AND_DISK_SER());

            JavaRDD<DataSet> validationRdd =
                    sparkContext.<DataSet>objectFile(validationRddPath)
                            .persist(StorageLevel.MEMORY_AND_DISK_SER());

            DatasetSummary trainSummary = summarize(trainRdd);
            DatasetSummary validationSummary = summarize(validationRdd);

            LOG.info(
                    "Loaded {} training examples in {} DataSet batches.",
                    trainSummary.examples,
                    trainSummary.batches);
            LOG.info(
                    "Loaded {} validation examples in {} DataSet batches.",
                    validationSummary.examples,
                    validationSummary.batches);

            ComputationGraph stageOneModel =
                    ModelSerializer.restoreComputationGraph(
                            stageOneModelFile);

            ComputationGraph fullyUnfrozenModel =
                    configureFullyUnfrozenFineTuning(stageOneModel);
            fullyUnfrozenModel.setListeners(
                    new ScoreIterationListener(10));

            ParameterAveragingTrainingMaster trainingMaster =
                    new ParameterAveragingTrainingMaster.Builder(
                            SOURCE_BATCH_SIZE)
                            .batchSizePerWorker(WORKER_BATCH_SIZE)
                            .averagingFrequency(AVERAGING_FREQUENCY)
                            .workerPrefetchNumBatches(
                                    WORKER_PREFETCH_BATCHES)
                            .build();

            SparkComputationGraph sparkNetwork =
                    new SparkComputationGraph(
                            sparkContext,
                            fullyUnfrozenModel,
                            trainingMaster);

            ensureParentDirectory(bestModelFile);

            trainWithEarlyStopping(
                    sparkNetwork,
                    trainRdd,
                    validationRdd,
                    trainSummary,
                    validationSummary,
                    maxEpochs,
                    patience,
                    bestModelFile);

            trainRdd.unpersist(false);
            validationRdd.unpersist(false);
        }
    }

    /**
     * Spark master URL, executor count, executor cores, and memory are
     * supplied through spark-submit rather than embedded in the code.
     */
    private static SparkConf createSparkConfiguration() {
        return new SparkConf()
                .setAppName("TinyImageNet-Darknet19-Spark-DL4J")
                .set(
                        "spark.serializer",
                        "org.apache.spark.serializer.KryoSerializer")
                .set(
                        "spark.kryo.registrator",
                        "org.nd4j.kryo.Nd4jRegistrator")
                .set("spark.kryoserializer.buffer", "64m")
                .set("spark.kryoserializer.buffer.max", "512m");
    }

    /**
     * Applies the second-stage configuration without setting a feature
     * extractor, leaving the complete Darknet19 network trainable.
     */
    private static ComputationGraph configureFullyUnfrozenFineTuning(
            ComputationGraph stageOneModel) {

        FineTuneConfiguration configuration =
                new FineTuneConfiguration.Builder()
                        .seed(SEED)
                        .optimizationAlgo(
                                OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
                        .gradientNormalization(
                                GradientNormalization.None)
                        .updater(
                                new Adam.Builder()
                                        .learningRate(
                                                FINE_TUNING_LEARNING_RATE)
                                        .build())
                        .l2(L2)
                        .trainingWorkspaceMode(
                                WorkspaceMode.ENABLED)
                        .inferenceWorkspaceMode(
                                WorkspaceMode.ENABLED)
                        .build();

        return new TransferLearning.GraphBuilder(stageOneModel)
                .fineTuneConfiguration(configuration)
                .build();
    }

    private static void trainWithEarlyStopping(
            SparkComputationGraph sparkNetwork,
            JavaRDD<DataSet> trainRdd,
            JavaRDD<DataSet> validationRdd,
            DatasetSummary trainSummary,
            DatasetSummary validationSummary,
            int maxEpochs,
            int patience,
            File bestModelFile) throws Exception {

        double bestValidationAccuracy =
                Double.NEGATIVE_INFINITY;
        int bestEpoch = 0;
        int epochsWithoutImprovement = 0;

        for (int epoch = 1; epoch <= maxEpochs; epoch++) {
            long trainingStart = System.nanoTime();
            sparkNetwork.fit(trainRdd);
            double trainingSeconds =
                    elapsedSeconds(trainingStart);

            long evaluationStart = System.nanoTime();
            Evaluation evaluation =
                    sparkNetwork.evaluate(validationRdd);
            double evaluationSeconds =
                    elapsedSeconds(evaluationStart);

            EpochMetrics metrics = EpochMetrics.from(
                    evaluation,
                    trainingSeconds,
                    evaluationSeconds,
                    trainSummary,
                    validationSummary);

            logEpoch(epoch, maxEpochs, metrics);

            if (metrics.accuracy
                    > bestValidationAccuracy
                    + MINIMUM_IMPROVEMENT) {

                bestValidationAccuracy = metrics.accuracy;
                bestEpoch = epoch;
                epochsWithoutImprovement = 0;

                ModelSerializer.writeModel(
                        sparkNetwork.getNetwork(),
                        bestModelFile,
                        true);

                LOG.info(
                        "Saved a new best checkpoint at epoch {} "
                                + "with validation accuracy {}.",
                        epoch,
                        formatMetric(bestValidationAccuracy));
            } else {
                epochsWithoutImprovement++;

                LOG.info(
                        "No validation-accuracy improvement for "
                                + "{} epoch(s); patience={}.",
                        epochsWithoutImprovement,
                        patience);
            }

            if (epochsWithoutImprovement >= patience) {
                LOG.info(
                        "Early stopping at epoch {}. Best epoch={} "
                                + "with validation accuracy={}.",
                        epoch,
                        bestEpoch,
                        formatMetric(bestValidationAccuracy));
                break;
            }
        }

        LOG.info(
                "Best model retained from epoch {} at {}.",
                bestEpoch,
                bestModelFile.getAbsolutePath());
    }

    private static DatasetSummary summarize(
            JavaRDD<DataSet> dataRdd) {

        long batches = dataRdd.count();

        long examples = dataRdd
                .map(dataSet -> (long) dataSet.numExamples())
                .fold(0L, Long::sum);

        return new DatasetSummary(batches, examples);
    }

    private static void logEpoch(
            int epoch,
            int totalEpochs,
            EpochMetrics metrics) {

        LOG.info(
                "Epoch {}/{} | train={} s | train throughput={} img/s "
                        + "| validation={} s | validation throughput={} img/s "
                        + "| avg. validation batch latency={} ms "
                        + "| accuracy={} | macro-precision={} "
                        + "| macro-recall={} | macro-F1={}",
                epoch,
                totalEpochs,
                formatTime(metrics.trainingSeconds),
                formatTime(metrics.trainingThroughput),
                formatTime(metrics.evaluationSeconds),
                formatTime(metrics.evaluationThroughput),
                formatTime(metrics.averageBatchLatencyMilliseconds),
                formatMetric(metrics.accuracy),
                formatMetric(metrics.macroPrecision),
                formatMetric(metrics.macroRecall),
                formatMetric(metrics.macroF1));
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

    private static final class DatasetSummary {
        private final long batches;
        private final long examples;

        private DatasetSummary(
                long batches,
                long examples) {
            this.batches = batches;
            this.examples = examples;
        }
    }

    private static final class EpochMetrics {
        private final double trainingSeconds;
        private final double evaluationSeconds;
        private final double trainingThroughput;
        private final double evaluationThroughput;
        private final double averageBatchLatencyMilliseconds;
        private final double accuracy;
        private final double macroPrecision;
        private final double macroRecall;
        private final double macroF1;

        private EpochMetrics(
                double trainingSeconds,
                double evaluationSeconds,
                double trainingThroughput,
                double evaluationThroughput,
                double averageBatchLatencyMilliseconds,
                double accuracy,
                double macroPrecision,
                double macroRecall,
                double macroF1) {

            this.trainingSeconds = trainingSeconds;
            this.evaluationSeconds = evaluationSeconds;
            this.trainingThroughput = trainingThroughput;
            this.evaluationThroughput = evaluationThroughput;
            this.averageBatchLatencyMilliseconds =
                    averageBatchLatencyMilliseconds;
            this.accuracy = accuracy;
            this.macroPrecision = macroPrecision;
            this.macroRecall = macroRecall;
            this.macroF1 = macroF1;
        }

        private static EpochMetrics from(
                Evaluation evaluation,
                double trainingSeconds,
                double evaluationSeconds,
                DatasetSummary trainSummary,
                DatasetSummary validationSummary) {

            double trainingThroughput =
                    trainSummary.examples / trainingSeconds;
            double evaluationThroughput =
                    validationSummary.examples / evaluationSeconds;
            double averageBatchLatencyMilliseconds =
                    evaluationSeconds * 1000.0
                            / validationSummary.batches;

            return new EpochMetrics(
                    trainingSeconds,
                    evaluationSeconds,
                    trainingThroughput,
                    evaluationThroughput,
                    averageBatchLatencyMilliseconds,
                    evaluation.accuracy(),
                    evaluation.precision(
                            EvaluationAveraging.Macro),
                    evaluation.recall(
                            EvaluationAveraging.Macro),
                    evaluation.f1(
                            EvaluationAveraging.Macro));
        }
    }
}
