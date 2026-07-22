package org.example;

import java.io.File;

import org.datavec.image.loader.CifarLoader;
import org.deeplearning4j.datasets.fetchers.DataSetType;
import org.deeplearning4j.datasets.iterator.impl.Cifar10DataSetIterator;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.GradientNormalization;
import org.deeplearning4j.nn.conf.WorkspaceMode;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.transferlearning.FineTuneConfiguration;
import org.deeplearning4j.nn.transferlearning.TransferLearning;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.evaluation.EvaluationAveraging;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Core single-node CPU example for adapting an ImageNet-pretrained
 * Darknet19 model to CIFAR-10 with DL4J.
 *
 * <p>This public version retains only the model adaptation, training,
 * timing, evaluation, and model-saving logic. Dataset preparation and
 * institution-specific deployment paths are intentionally omitted.</p>
 */
public final class DarkNetCIFAR10Dl4jClassifierCPU {

    private static final Logger LOG =
            LoggerFactory.getLogger(DarkNetCIFAR10Dl4jClassifierCPU.class);

    private static final int HEIGHT = 224;
    private static final int WIDTH = 224;
    private static final int NUM_CLASSES = CifarLoader.NUM_LABELS;
    private static final int BATCH_SIZE = 64;
    private static final int DEFAULT_EPOCHS = 15;

    private static final long SEED = 123L;
    private static final double LEARNING_RATE = 1.0e-5;
    private static final double L2 = 1.0e-5;

    private DarkNetCIFAR10Dl4jClassifierCPU() {
        // Utility class
    }

    public static void main(String[] args) throws Exception {
        /*
         * Usage:
         *   java ... DarkNetCIFAR10Dl4jClassifierCPU \
         *       <pretrained-model.zip> <output-model.zip> [epochs]
         */
        if (args.length < 2) {
            throw new IllegalArgumentException(
                    "Usage: <pretrained-model.zip> <output-model.zip> [epochs]");
        }

        File pretrainedModelFile = new File(args[0]);
        File outputModelFile = new File(args[1]);
        int epochs = args.length >= 3
                ? Integer.parseInt(args[2])
                : DEFAULT_EPOCHS;

        if (!pretrainedModelFile.isFile()) {
            throw new IllegalArgumentException(
                    "Pretrained model not found: "
                            + pretrainedModelFile.getAbsolutePath());
        }

        configureCpuBackend();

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
                ModelSerializer.restoreComputationGraph(pretrainedModelFile);

        ComputationGraph model = buildCifar10Model(pretrainedModel);
        model.setListeners(new ScoreIterationListener(10));

        LOG.info("Adapted model summary:\n{}", model.summary());

        trainAndEvaluate(model, trainIterator, testIterator, epochs);

        ModelSerializer.writeModel(model, outputModelFile, true);
        LOG.info("Saved trained model to {}", outputModelFile.getAbsolutePath());
    }

    private static void configureCpuBackend() {
        System.setProperty("org.bytedeco.cuda.load", "false");
        System.setProperty(
                "org.nd4j.linalg.defaultbackend",
                "org.nd4j.linalg.cpu.nativecpu.CpuBackend");
    }

    /**
     * Replaces the original ImageNet classification head with a
     * 10-class softmax output layer while retaining the pretrained
     * Darknet19 feature extractor.
     */
    private static ComputationGraph buildCifar10Model(
            ComputationGraph pretrainedModel) {

        FineTuneConfiguration fineTuneConfiguration =
                new FineTuneConfiguration.Builder()
                        .seed(SEED)
                        .optimizationAlgo(
                                OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
                        .gradientNormalization(GradientNormalization.None)
                        .updater(new Adam.Builder()
                                .learningRate(LEARNING_RATE)
                                .build())
                        .l2(L2)
                        .trainingWorkspaceMode(WorkspaceMode.ENABLED)
                        .inferenceWorkspaceMode(WorkspaceMode.ENABLED)
                        .build();

        return new TransferLearning.GraphBuilder(pretrainedModel)
                .fineTuneConfiguration(fineTuneConfiguration)
                .removeVertexKeepConnections("fc1000")
                .removeVertexKeepConnections("loss")
                .removeVertexKeepConnections("softmax")
                .addLayer(
                        "cifar10_output",
                        new OutputLayer.Builder(
                                LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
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

            long trainStart = System.nanoTime();
            model.fit(trainIterator);
            double trainSeconds =
                    (System.nanoTime() - trainStart) / 1_000_000_000.0;

            testIterator.reset();

            long evalStart = System.nanoTime();
            Evaluation evaluation = model.evaluate(testIterator);
            double evalSeconds =
                    (System.nanoTime() - evalStart) / 1_000_000_000.0;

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
                    epochs,
                    String.format("%.2f", trainSeconds),
                    String.format("%.2f", evalSeconds),
                    String.format("%.4f", accuracy),
                    String.format("%.4f", macroPrecision),
                    String.format("%.4f", macroRecall),
                    String.format("%.4f", macroF1));
        }
    }
}
