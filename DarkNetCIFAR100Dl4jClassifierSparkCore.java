package org.example;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.apache.spark.SparkConf;
import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.storage.StorageLevel;
import org.datavec.api.io.labels.ParentPathLabelGenerator;
import org.datavec.api.split.FileSplit;
import org.datavec.image.loader.NativeImageLoader;
import org.datavec.image.recordreader.ImageRecordReader;
import org.deeplearning4j.datasets.datavec.RecordReaderDataSetIterator;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.GradientNormalization;
import org.deeplearning4j.nn.conf.WorkspaceMode;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.transferlearning.FineTuneConfiguration;
import org.deeplearning4j.nn.transferlearning.TransferLearning;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.deeplearning4j.spark.api.TrainingMaster;
import org.deeplearning4j.spark.impl.graph.SparkComputationGraph;
import org.deeplearning4j.spark.impl.paramavg.ParameterAveragingTrainingMaster;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.evaluation.EvaluationAveraging;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.api.preprocessor.ImagePreProcessingScaler;
import org.nd4j.linalg.learning.config.Adam;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Minimal Spark-DL4J example for fully unfrozen CIFAR-100 fine-tuning.
 *
 * <p>This public version retains the principal experimental logic:
 * model loading, fine-tuning configuration, Spark parameter averaging,
 * distributed training, distributed evaluation, timing, and model
 * persistence. The dataset-loading method is intentionally kept simple
 * and should be replaced by the deployment-specific data pipeline.</p>
 *
 * <p>Recommended execution:</p>
 *
 * <pre>
 * spark-submit \
 *   --class org.example.DarkNetCIFAR100Dl4jClassifierSparkCore \
 *   application.jar \
 *   /path/to/cifar100/train \
 *   /path/to/cifar100/test \
 *   /path/to/fine-tuned-darknet19.zip \
 *   /path/to/output-model.zip \
 *   15
 * </pre>
 */
public final class DarkNetCIFAR100Dl4jClassifierSparkCore {

    private static final Logger LOG =
            LoggerFactory.getLogger(
                    DarkNetCIFAR100Dl4jClassifierSparkCore.class);

    private static final int HEIGHT = 224;
    private static final int WIDTH = 224;
    private static final int CHANNELS = 3;
    private static final int NUM_CLASSES = 100;

    private static final int SOURCE_BATCH_SIZE = 64;
    private static final int WORKER_BATCH_SIZE = 8;
    private static final int AVERAGING_FREQUENCY = 5;
    private static final int DEFAULT_EPOCHS = 15;

    private static final long SEED = 123L;
    private static final double FINE_TUNING_LEARNING_RATE = 1.0e-5;
    private static final double L2 = 1.0e-5;

    private DarkNetCIFAR100Dl4jClassifierSparkCore() {
        // Utility class
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 4) {
            throw new IllegalArgumentException(
                    "Usage: <train-dir> <test-dir> <input-model.zip> "
                            + "<output-model.zip> [epochs]");
        }

        File trainDirectory = requireDirectory(args[0], "training directory");
        File testDirectory = requireDirectory(args[1], "test directory");
        File inputModelFile = requireFile(args[2], "input model");
        File outputModelFile = new File(args[3]);
        int epochs = args.length >= 5
                ? Integer.parseInt(args[4])
                : DEFAULT_EPOCHS;

        SparkConf sparkConf = createSparkConfiguration();

        try (JavaSparkContext sparkContext =
                     new JavaSparkContext(sparkConf)) {

            /*
             * The public loader below is deliberately simple. The paper's
             * deployment-specific ingestion and storage configuration can
             * be connected here without changing the training procedure.
             */
            DataSetIterator trainIterator =
                    createImageIterator(trainDirectory, true);
            DataSetIterator testIterator =
                    createImageIterator(testDirectory, false);

            JavaRDD<DataSet> trainRdd =
                    iteratorToRdd(trainIterator, sparkContext)
                            .persist(StorageLevel.MEMORY_AND_DISK_SER());

            JavaRDD<DataSet> testRdd =
                    iteratorToRdd(testIterator, sparkContext)
                            .persist(StorageLevel.MEMORY_AND_DISK_SER());

            // Materialize both RDDs before the first timed epoch.
            long trainingBatches = trainRdd.count();
            long testBatches = testRdd.count();
            LOG.info(
                    "Prepared {} training batches and {} test batches.",
                    trainingBatches,
                    testBatches);

            ComputationGraph baseModel =
                    ModelSerializer.restoreComputationGraph(inputModelFile);

            ComputationGraph model =
                    configureFullyUnfrozenFineTuning(baseModel);
            model.setListeners(new ScoreIterationListener(10));

            TrainingMaster<DataSet, DataSet> trainingMaster =
                    new ParameterAveragingTrainingMaster.Builder(
                            SOURCE_BATCH_SIZE)
                            .batchSizePerWorker(WORKER_BATCH_SIZE)
                            .averagingFrequency(AVERAGING_FREQUENCY)
                            .workerPrefetchNumBatches(0)
                            .build();

            SparkComputationGraph sparkNetwork =
                    new SparkComputationGraph(
                            sparkContext,
                            model,
                            trainingMaster);

            LOG.info(
                    "Starting distributed training for {} epochs; "
                            + "worker batch size={}, averaging frequency={}.",
                    epochs,
                    WORKER_BATCH_SIZE,
                    AVERAGING_FREQUENCY);

            for (int epoch = 1; epoch <= epochs; epoch++) {
                long trainStart = System.nanoTime();
                sparkNetwork.fit(trainRdd);
                double trainSeconds =
                        elapsedSeconds(trainStart);

                long evaluationStart = System.nanoTime();
                Evaluation evaluation =
                        sparkNetwork.evaluate(testRdd);
                double evaluationSeconds =
                        elapsedSeconds(evaluationStart);

                logEpochResult(
                        epoch,
                        epochs,
                        trainSeconds,
                        evaluationSeconds,
                        evaluation);
            }

            ensureParentDirectory(outputModelFile);
            ModelSerializer.writeModel(
                    sparkNetwork.getNetwork(),
                    outputModelFile,
                    true);

            LOG.info(
                    "Saved final model to {}",
                    outputModelFile.getAbsolutePath());

            trainRdd.unpersist(false);
            testRdd.unpersist(false);
        }
    }

    /**
     * Uses the cluster master and resource settings supplied by
     * spark-submit. No institution-specific master URL is embedded.
     */
    private static SparkConf createSparkConfiguration() {
        return new SparkConf()
                .setAppName("CIFAR100-Darknet19-Spark-DL4J")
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
     * Applies the final fully unfrozen fine-tuning configuration to an
     * already adapted Darknet19 model.
     */
    private static ComputationGraph configureFullyUnfrozenFineTuning(
            ComputationGraph baseModel) {

        FineTuneConfiguration fineTuneConfiguration =
                new FineTuneConfiguration.Builder()
                        .seed(SEED)
                        .optimizationAlgo(
                                OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
                        .gradientNormalization(GradientNormalization.None)
                        .updater(
                                new Adam.Builder()
                                        .learningRate(
                                                FINE_TUNING_LEARNING_RATE)
                                        .build())
                        .l2(L2)
                        .trainingWorkspaceMode(WorkspaceMode.ENABLED)
                        .inferenceWorkspaceMode(WorkspaceMode.ENABLED)
                        .build();

        /*
         * No feature extractor is set here, so all layers remain
         * trainable during this stage.
         */
        return new TransferLearning.GraphBuilder(baseModel)
                .fineTuneConfiguration(fineTuneConfiguration)
                .build();
    }

    /**
     * Simplified image-folder loader. Each class is represented by one
     * parent directory. This method is not intended to document the
     * complete production data-ingestion implementation.
     */
    private static DataSetIterator createImageIterator(
            File dataDirectory,
            boolean training) throws Exception {

        Random random = training ? new Random(SEED) : null;

        FileSplit fileSplit = new FileSplit(
                dataDirectory,
                NativeImageLoader.ALLOWED_FORMATS,
                random);

        ImageRecordReader recordReader = new ImageRecordReader(
                HEIGHT,
                WIDTH,
                CHANNELS,
                new ParentPathLabelGenerator());

        recordReader.initialize(fileSplit);

        RecordReaderDataSetIterator iterator =
                new RecordReaderDataSetIterator(
                        recordReader,
                        SOURCE_BATCH_SIZE,
                        1,
                        NUM_CLASSES);

        iterator.setPreProcessor(new ImagePreProcessingScaler(0, 1));
        return iterator;
    }

    /**
     * Converts the iterator output to an RDD for this minimal example.
     * Large deployments should replace this driver-side materialization
     * with a storage-aware distributed ingestion pipeline.
     */
    private static JavaRDD<DataSet> iteratorToRdd(
            DataSetIterator iterator,
            JavaSparkContext sparkContext) {

        List<DataSet> batches = new ArrayList<>();
        iterator.reset();

        while (iterator.hasNext()) {
            batches.add(iterator.next());
        }

        int partitions = Math.max(
                1,
                sparkContext.defaultParallelism());

        return sparkContext.parallelize(batches, partitions);
    }

    private static void logEpochResult(
            int epoch,
            int totalEpochs,
            double trainSeconds,
            double evaluationSeconds,
            Evaluation evaluation) {

        double accuracy = evaluation.accuracy();
        double macroPrecision =
                evaluation.precision(EvaluationAveraging.Macro);
        double macroRecall =
                evaluation.recall(EvaluationAveraging.Macro);
        double macroF1 =
                evaluation.f1(EvaluationAveraging.Macro);

        LOG.info(
                "Epoch {}/{} | train={} s | eval={} s | "
                        + "accuracy={} | macro-precision={} | "
                        + "macro-recall={} | macro-F1={}",
                epoch,
                totalEpochs,
                format(trainSeconds),
                format(evaluationSeconds),
                formatMetric(accuracy),
                formatMetric(macroPrecision),
                formatMetric(macroRecall),
                formatMetric(macroF1));
    }

    private static double elapsedSeconds(long startTimeNanos) {
        return (System.nanoTime() - startTimeNanos)
                / 1_000_000_000.0;
    }

    private static String format(double value) {
        return String.format("%.2f", value);
    }

    private static String formatMetric(double value) {
        return String.format("%.4f", value);
    }

    private static File requireDirectory(
            String path,
            String description) {

        File file = new File(path);
        if (!file.isDirectory()) {
            throw new IllegalArgumentException(
                    "Invalid " + description + ": "
                            + file.getAbsolutePath());
        }
        return file;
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
        File parent = outputFile.getAbsoluteFile().getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IllegalStateException(
                    "Unable to create output directory: "
                            + parent.getAbsolutePath());
        }
    }
}
