package org.example;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.IOException;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

import org.apache.spark.SparkConf;
import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.broadcast.Broadcast;
import org.apache.spark.storage.StorageLevel;

/**
 * Reconstructed core implementation of the memory-pathway micro-benchmark
 * described in Section 5.3 of the paper.
 *
 * <p>The class provides two independent modes:</p>
 * <ol>
 *   <li>{@code socket-server}: sends one preconstructed 38.5 MB float32
 *       mini-batch payload to the Python socket client.</li>
 *   <li>{@code spark}: traverses 100 preloaded mini-batch payloads entirely
 *       within a JVM Spark {@code local[*]} process.</li>
 * </ol>
 *
 * <p>Each logical payload contains:</p>
 * <pre>
 * 64 * 224 * 224 * 3 = 9,633,792 float32 values
 * </pre>
 *
 * <p>For the paper-aligned run, pass a binary file containing one
 * preprocessed CIFAR-10 mini-batch in big-endian float32 order. The file
 * must contain exactly 38,535,168 bytes. If no file is supplied, the
 * program generates a synthetic payload filled with 0.5 for smoke testing.</p>
 *
 * <p>The code measures data-path traversal only. It does not perform neural
 * network training and should not be interpreted as a complete comparison
 * between JVM- and Python-based deep-learning frameworks.</p>
 */
public final class MemoryPathBenchmark {

    private static final int MINI_BATCH_SIZE = 64;
    private static final int HEIGHT = 224;
    private static final int WIDTH = 224;
    private static final int CHANNELS = 3;

    private static final int FLOATS_PER_PAYLOAD =
            MINI_BATCH_SIZE * HEIGHT * WIDTH * CHANNELS;
    private static final int BYTES_PER_FLOAT = Float.BYTES;
    private static final int BYTES_PER_PAYLOAD =
            FLOATS_PER_PAYLOAD * BYTES_PER_FLOAT;

    private static final int DEFAULT_PAYLOAD_COUNT = 100;
    private static final int DEFAULT_PARTITION_COUNT = 100;
    private static final int DEFAULT_WARMUP_RUNS = 1;
    private static final int DEFAULT_MEASURED_RUNS = 5;
    private static final int DEFAULT_PORT = 9999;
    private static final int DEFAULT_SOCKET_RUNS = 1;

    private static final float SYNTHETIC_VALUE = 0.5f;
    private static final int READY_SIGNAL = 1;

    private MemoryPathBenchmark() {
        // Utility class
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);

        if (args.length == 0) {
            printUsage();
            return;
        }

        switch (args[0]) {
            case "spark":
                runJvmSparkBenchmark(
                        readPositiveInt(args, 1, DEFAULT_PAYLOAD_COUNT),
                        readPositiveInt(args, 2, DEFAULT_PARTITION_COUNT),
                        readNonNegativeInt(args, 3, DEFAULT_WARMUP_RUNS),
                        readPositiveInt(args, 4, DEFAULT_MEASURED_RUNS),
                        readOptionalFile(args, 5));
                break;

            case "socket-server":
                runSocketServer(
                        readPositiveInt(args, 1, DEFAULT_PORT),
                        readPositiveInt(args, 2, DEFAULT_SOCKET_RUNS),
                        readOptionalFile(args, 3));
                break;

            default:
                throw new IllegalArgumentException(
                        "Unknown mode: " + args[0]);
        }
    }

    /**
     * JVM Spark memory-pathway benchmark.
     *
     * <p>The payload RDD is generated and materialized before the warm-up and
     * measured traversals. The timed action maps each float array to its
     * checksum and reduces the partial checksums. Disk access, SparkContext
     * startup, payload construction, and cache materialization are outside the
     * measured interval.</p>
     */
    private static void runJvmSparkBenchmark(
            int payloadCount,
            int partitionCount,
            int warmupRuns,
            int measuredRuns,
            File payloadFile) throws IOException {

        float[] templatePayload = loadPayload(payloadFile);
        double checksumPerPayload = sumPayload(templatePayload);

        SparkConf configuration = new SparkConf()
                .setAppName("JvmSparkMemoryPathBenchmark")
                .setMaster("local[*]")
                .set("spark.driver.memory", "8g")
                .set(
                        "spark.serializer",
                        "org.apache.spark.serializer.KryoSerializer")
                .set("spark.rdd.compress", "false")
                .set("spark.default.parallelism",
                        Integer.toString(partitionCount))
                .set("spark.ui.enabled", "false");

        try (JavaSparkContext context =
                     new JavaSparkContext(configuration)) {

            context.setLogLevel("WARN");

            Broadcast<float[]> templateBroadcast =
                    context.broadcast(templatePayload);

            List<Integer> payloadIds = new ArrayList<>(payloadCount);
            for (int index = 0; index < payloadCount; index++) {
                payloadIds.add(index);
            }

            JavaRDD<float[]> payloadRdd = context
                    .parallelize(payloadIds, partitionCount)
                    .map(ignored ->
                            templateBroadcast.value().clone())
                    .persist(StorageLevel.MEMORY_ONLY_SER());

            // Materialize all payloads before timing.
            long materializedPayloads = payloadRdd.count();
            if (materializedPayloads != payloadCount) {
                throw new IllegalStateException(
                        "Unexpected payload count: "
                                + materializedPayloads);
            }

            // Cached arrays are independent of the broadcast after cloning.
            templateBroadcast.destroy();

            double expectedChecksum =
                    payloadCount * checksumPerPayload;

            printBenchmarkDescription(
                    "JVM Spark",
                    payloadCount,
                    partitionCount,
                    warmupRuns,
                    measuredRuns,
                    payloadFile);

            for (int run = 1; run <= warmupRuns; run++) {
                double checksum = traverseInJvm(payloadRdd);
                validateChecksum(checksum, expectedChecksum);
                System.out.printf(
                        "Warm-up %d/%d complete; checksum=%.6f%n",
                        run,
                        warmupRuns,
                        checksum);
            }

            double[] elapsedTimes = new double[measuredRuns];

            for (int run = 0; run < measuredRuns; run++) {
                long start = System.nanoTime();
                double checksum = traverseInJvm(payloadRdd);
                elapsedTimes[run] =
                        (System.nanoTime() - start)
                                / 1_000_000_000.0;

                validateChecksum(checksum, expectedChecksum);

                System.out.printf(
                        "Measured run %d/%d: %.6f s; checksum=%.6f%n",
                        run + 1,
                        measuredRuns,
                        elapsedTimes[run],
                        checksum);
            }

            printStatistics("JVM Spark traversal", elapsedTimes);
            payloadRdd.unpersist(false);
        }
    }

    private static double traverseInJvm(
            JavaRDD<float[]> payloadRdd) {

        return payloadRdd
                .mapToDouble(MemoryPathBenchmark::sumPayload)
                .sum();
    }

    private static float[] loadPayload(
            File payloadFile) throws IOException {

        if (payloadFile == null) {
            float[] payload =
                    new float[FLOATS_PER_PAYLOAD];
            Arrays.fill(payload, SYNTHETIC_VALUE);
            return payload;
        }

        byte[] bytes = Files.readAllBytes(payloadFile.toPath());
        if (bytes.length != BYTES_PER_PAYLOAD) {
            throw new IllegalArgumentException(
                    "Payload file must contain exactly "
                            + BYTES_PER_PAYLOAD
                            + " bytes, but contained "
                            + bytes.length
                            + ": "
                            + payloadFile.getAbsolutePath());
        }

        float[] payload = new float[FLOATS_PER_PAYLOAD];
        ByteBuffer buffer =
                ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN);

        for (int index = 0;
             index < FLOATS_PER_PAYLOAD;
             index++) {
            payload[index] = buffer.getFloat();
        }

        return payload;
    }

    private static double sumPayload(float[] payload) {
        double sum = 0.0;
        for (float value : payload) {
            sum += value;
        }
        return sum;
    }

    /**
     * Raw Java-to-Python socket pathway used for the isolated transfer test.
     *
     * <p>The byte payload is constructed before accepting a connection. For
     * every run, the server first sends metadata, then waits for a one-byte
     * ready signal from the Python client. This prevents payload transmission
     * from beginning before the client starts its timer.</p>
     */
    private static void runSocketServer(
            int port,
            int expectedConnections,
            File payloadFile) throws IOException {

        float[] payload = loadPayload(payloadFile);
        byte[] payloadBytes = toNetworkOrderBytes(payload);

        System.out.printf(
                "Prepared one payload: %,d float32 values, %,d bytes "
                        + "(%.2f MiB); source=%s.%n",
                FLOATS_PER_PAYLOAD,
                payloadBytes.length,
                payloadBytes.length / (1024.0 * 1024.0),
                payloadFile == null
                        ? "synthetic"
                        : payloadFile.getAbsolutePath());

        try (ServerSocket serverSocket = new ServerSocket(port)) {
            serverSocket.setReuseAddress(true);

            System.out.printf(
                    "Socket server listening on port %d for %d run(s).%n",
                    port,
                    expectedConnections);

            for (int run = 1; run <= expectedConnections; run++) {
                try (Socket socket = serverSocket.accept();
                     DataInputStream input =
                             new DataInputStream(
                                     new BufferedInputStream(
                                             socket.getInputStream()));
                     DataOutputStream output =
                             new DataOutputStream(
                                     new BufferedOutputStream(
                                             socket.getOutputStream()))) {

                    socket.setTcpNoDelay(true);

                    output.writeInt(FLOATS_PER_PAYLOAD);
                    output.writeInt(payloadBytes.length);
                    output.flush();

                    int ready = input.readUnsignedByte();
                    if (ready != READY_SIGNAL) {
                        throw new IOException(
                                "Unexpected client ready signal: "
                                        + ready);
                    }

                    long sendStart = System.nanoTime();
                    output.write(payloadBytes);
                    output.flush();
                    double sendSeconds =
                            (System.nanoTime() - sendStart)
                                    / 1_000_000_000.0;

                    System.out.printf(
                            "Socket run %d/%d: server send completed "
                                    + "in %.6f s.%n",
                            run,
                            expectedConnections,
                            sendSeconds);
                }
            }
        }
    }

    private static byte[] toNetworkOrderBytes(
            float[] payload) {

        ByteBuffer buffer = ByteBuffer
                .allocate(BYTES_PER_PAYLOAD)
                .order(ByteOrder.BIG_ENDIAN);

        for (float value : payload) {
            buffer.putFloat(value);
        }

        return buffer.array();
    }

    private static void validateChecksum(
            double actual,
            double expected) {

        double tolerance =
                Math.max(1.0, Math.abs(expected) * 1.0e-9);

        if (Math.abs(actual - expected) > tolerance) {
            throw new IllegalStateException(
                    "Checksum mismatch: expected "
                            + expected
                            + ", observed "
                            + actual);
        }
    }

    private static void printBenchmarkDescription(
            String implementation,
            int payloadCount,
            int partitionCount,
            int warmupRuns,
            int measuredRuns,
            File payloadFile) {

        double aggregateGiB =
                (double) payloadCount
                        * BYTES_PER_PAYLOAD
                        / (1024.0 * 1024.0 * 1024.0);

        System.out.println();
        System.out.println("=== Memory-pathway benchmark ===");
        System.out.println("Implementation: " + implementation);
        System.out.println(
                "Payload source: "
                        + (payloadFile == null
                        ? "synthetic smoke-test payload"
                        : payloadFile.getAbsolutePath()));
        System.out.printf(
                "Payload shape: %d x %d x %d x %d%n",
                MINI_BATCH_SIZE,
                HEIGHT,
                WIDTH,
                CHANNELS);
        System.out.printf(
                "Values per payload: %,d float32%n",
                FLOATS_PER_PAYLOAD);
        System.out.printf(
                "Raw bytes per payload: %,d (%.2f MiB)%n",
                BYTES_PER_PAYLOAD,
                BYTES_PER_PAYLOAD / (1024.0 * 1024.0));
        System.out.printf(
                "Payloads: %d; aggregate raw data: %.3f GiB%n",
                payloadCount,
                aggregateGiB);
        System.out.printf(
                "Partitions: %d; warm-up runs: %d; measured runs: %d%n",
                partitionCount,
                warmupRuns,
                measuredRuns);
        System.out.println(
                "Timed operation: cached payload traversal and checksum.");
        System.out.println(
                "No forced garbage collection is performed; runtime GC "
                        + "occurring during traversal is included.");
        System.out.println("================================");
    }

    private static void printStatistics(
            String label,
            double[] values) {

        double mean = mean(values);
        double standardDeviation =
                sampleStandardDeviation(values, mean);

        System.out.printf(
                "%s mean ± sample SD: %.6f ± %.6f s "
                        + "(n=%d)%n",
                label,
                mean,
                standardDeviation,
                values.length);
    }

    private static double mean(double[] values) {
        double total = 0.0;
        for (double value : values) {
            total += value;
        }
        return total / values.length;
    }

    private static double sampleStandardDeviation(
            double[] values,
            double mean) {

        if (values.length < 2) {
            return 0.0;
        }

        double squaredDifferenceSum = 0.0;
        for (double value : values) {
            double difference = value - mean;
            squaredDifferenceSum += difference * difference;
        }

        return Math.sqrt(
                squaredDifferenceSum / (values.length - 1));
    }

    private static File readOptionalFile(
            String[] args,
            int index) {

        if (args.length <= index
                || args[index].isBlank()
                || "-".equals(args[index])) {
            return null;
        }

        File file = new File(args[index]);
        if (!file.isFile()) {
            throw new IllegalArgumentException(
                    "Payload file not found: "
                            + file.getAbsolutePath());
        }
        return file;
    }

    private static int readPositiveInt(
            String[] args,
            int index,
            int defaultValue) {

        int value = readInt(args, index, defaultValue);
        if (value <= 0) {
            throw new IllegalArgumentException(
                    "Argument " + index + " must be positive.");
        }
        return value;
    }

    private static int readNonNegativeInt(
            String[] args,
            int index,
            int defaultValue) {

        int value = readInt(args, index, defaultValue);
        if (value < 0) {
            throw new IllegalArgumentException(
                    "Argument " + index
                            + " must be non-negative.");
        }
        return value;
    }

    private static int readInt(
            String[] args,
            int index,
            int defaultValue) {

        return args.length > index
                ? Integer.parseInt(args[index])
                : defaultValue;
    }

    private static void printUsage() {
        System.out.println(
                "JVM Spark mode:\n"
                        + "  spark-submit --driver-memory 8g "
                        + "--class org.example.MemoryPathBenchmark "
                        + "<jar> spark "
                        + "[payloads=100] [partitions=100] "
                        + "[warmups=1] [runs=5] "
                        + "[payload-file|-]\n\n"
                        + "Socket server mode:\n"
                        + "  spark-submit --driver-memory 8g "
                        + "--class org.example.MemoryPathBenchmark "
                        + "<jar> socket-server "
                        + "[port=9999] [connections=1] "
                        + "[payload-file|-]\n\n"
                        + "The optional payload file must contain one "
                        + "64x224x224x3 mini-batch as exactly "
                        + BYTES_PER_PAYLOAD
                        + " big-endian float32 bytes.");
    }
}
