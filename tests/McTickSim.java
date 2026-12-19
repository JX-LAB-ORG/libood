import java.nio.file.*;
import java.util.*;
import java.util.concurrent.atomic.*;

public class McTickSim {
    static String readCpuList() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/thread-self/status"))) {
                if (line.startsWith("Cpus_allowed_list:")) {
                    return line.substring("Cpus_allowed_list:".length()).trim();
                }
            }
        } catch (Exception e) {
            return "err";
        }
        return "?";
    }

    public static void main(String[] args) throws Exception {
        AtomicBoolean running = new AtomicBoolean(true);
        AtomicLong bgOps = new AtomicLong(0);
        String[] bgCpus = new String[3];

        // Simulate Netty IO + Chunk Worker + GC churn threads competing with Server thread
        String[] bgNames = { "Netty Epoll Server IO #0", "Worker-Main-1", "Worker-Main-2" };
        Thread[] bgThreads = new Thread[bgNames.length];
        for (int i = 0; i < bgNames.length; i++) {
            final int idx = i;
            bgThreads[i] = new Thread(() -> {
                bgCpus[idx] = readCpuList();
                long acc = 0;
                while (running.get()) {
                    byte[] pkt = new byte[4096];
                    for (int k = 0; k < pkt.length; k += 64) {
                        pkt[k] = (byte)(k ^ acc);
                        acc += pkt[k];
                    }
                    bgOps.incrementAndGet();
                }
            }, bgNames[i]);
            bgThreads[i].start();
        }

        // Main Minecraft Server tick thread
        final String[] tickCpu = new String[1];
        final double[] mspt = new double[200];
        final long[] checksum = new long[1];

        Thread serverThread = new Thread(() -> {
            tickCpu[0] = readCpuList();
            int nEntities = 4096;
            double[] px = new double[nEntities];
            double[] py = new double[nEntities];
            double[] vx = new double[nEntities];
            for (int i = 0; i < nEntities; i++) {
                px[i] = i * 0.125;
                py[i] = (i & 63) * 0.5;
                vx[i] = ((i % 7) - 3) * 0.05;
            }
            // Warmup JIT
            for (int t = 0; t < 40; t++) {
                for (int i = 0; i < nEntities; i++) {
                    px[i] += vx[i];
                    py[i] = Math.sin(px[i]) * 0.25 + py[i] * 0.99;
                }
            }
            long cs = 0;
            for (int t = 0; t < mspt.length; t++) {
                long t0 = System.nanoTime();
                for (int rep = 0; rep < 25; rep++) {
                    for (int i = 0; i < nEntities; i++) {
                        px[i] += vx[i];
                        py[i] = Math.sin(px[i]) * 0.25 + py[i] * 0.99;
                        if (py[i] > 10.0) vx[i] = -vx[i];
                    }
                }
                long t1 = System.nanoTime();
                mspt[t] = (t1 - t0) / 1e6;
                cs += Double.doubleToRawLongBits(py[t & 4095]);
            }
            checksum[0] = cs;
        }, "Server thread");

        serverThread.start();
        serverThread.join();
        running.set(false);
        for (Thread bt : bgThreads) bt.join();

        Arrays.sort(mspt);
        double sum = 0;
        for (double v : mspt) sum += v;
        double avg = sum / mspt.length;
        double p50 = mspt[mspt.length / 2];
        double p95 = mspt[(int)(mspt.length * 0.95)];
        double p99 = mspt[(int)(mspt.length * 0.99)];

        System.out.printf("Server thread Cpus_allowed_list=%s | bg=[%s, %s, %s]%n",
                tickCpu[0], bgCpus[0], bgCpus[1], bgCpus[2]);
        System.out.printf("MSPT (200 ticks): avg=%.3f ms | p50=%.3f ms | p95=%.3f ms | p99=%.3f ms | max=%.3f ms | checksum=%d%n",
                avg, p50, p95, p99, mspt[mspt.length - 1], checksum[0]);
    }
}
