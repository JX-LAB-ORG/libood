import java.nio.file.Path;

public class OodRobBridge {
    static native int nativeTickBatch(
        int numObjects,
        double[] x, double[] y, double[] vx, double[] vy, double[] hp,
        long[] ticks, int[] src, int[] dst, int workIters, long[] outStats
    );

    static int xorshift32(int[] s) {
        int x = s[0];
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        s[0] = x;
        return x;
    }

    static void javaSeqBatch(
        double[] x, double[] y, double[] vx, double[] vy, double[] hp,
        long[] ticks, int[] src, int[] dst, int workIters
    ) {
        for (int k = 0; k < src.length; k++) {
            int s = src[k], d = dst[k];
            double dx = x[d] - x[s];
            double dy = y[d] - y[s];
            double acc = dx * 0.013 + dy * 0.017 + 1.0;
            for (int i = 0; i < workIters; i++) {
                acc = acc * 1.000013 + Math.sin(acc) * 0.0007 - Math.cos(acc * 0.5) * 0.0003;
            }
            double aAbs = Math.abs(acc);
            vx[s] += acc * 1e-4;
            vy[s] -= acc * 1e-4;
            x[s]  += vx[s] * 0.05;
            y[s]  += vy[s] * 0.05;
            hp[s] -= aAbs * 1e-5;
            ticks[s]++;

            vx[d] -= acc * 0.5e-4;
            x[d]  += vx[d] * 0.05;
            hp[d] += aAbs * 0.5e-5;
            ticks[d]++;
        }
    }

    static void runCase(String label, int nObjs, int nOps, int conflictPct, int workIters) {
        double[] rx = new double[nObjs], ry = new double[nObjs], rvx = new double[nObjs], rvy = new double[nObjs], rhp = new double[nObjs];
        double[] gx = new double[nObjs], gy = new double[nObjs], gvx = new double[nObjs], gvy = new double[nObjs], ghp = new double[nObjs];
        long[] rticks = new long[nObjs], gticks = new long[nObjs];
        for (int i = 0; i < nObjs; i++) {
            rx[i] = gx[i] = (i % 128) * 0.75 + 1.0;
            ry[i] = gy[i] = (i % 64) * 0.5 - 10.0;
            rvx[i] = gvx[i] = ((i % 17) - 8) * 0.05;
            rvy[i] = gvy[i] = ((i % 13) - 6) * 0.05;
            rhp[i] = ghp[i] = 20.0;
        }
        int[] src = new int[nOps], dst = new int[nOps];
        int[] rng = { 0x9E3779B9 ^ (conflictPct * 313) };
        int prevDst = 0;
        for (int k = 0; k < nOps; k++) {
            int si, di;
            if (k > 0 && Integer.remainderUnsigned(xorshift32(rng), 100) < conflictPct) {
                si = prevDst;
                di = Integer.remainderUnsigned(xorshift32(rng), nObjs);
            } else {
                si = (k * 2) % nObjs;
                di = (k * 2 + 1) % nObjs;
            }
            prevDst = di;
            src[k] = si;
            dst[k] = di;
        }

        long t0 = System.nanoTime();
        javaSeqBatch(rx, ry, rvx, rvy, rhp, rticks, src, dst, workIters);
        double javaMs = (System.nanoTime() - t0) / 1e6;

        long[] stats = new long[2];
        long t1 = System.nanoTime();
        nativeTickBatch(nObjs, gx, gy, gvx, gvy, ghp, gticks, src, dst, workIters, stats);
        double oodMs = (System.nanoTime() - t1) / 1e6;

        double maxErr = 0.0;
        boolean ticksOk = true;
        for (int i = 0; i < nObjs; i++) {
            double e = Math.abs(rx[i] - gx[i]) + Math.abs(ry[i] - gy[i]) + Math.abs(rhp[i] - ghp[i]);
            if (e > maxErr) maxErr = e;
            if (rticks[i] != gticks[i]) ticksOk = false;
        }
        boolean ok = ticksOk && maxErr < 1e-9;
        System.out.printf("  %-26s | JavaSeq=%7.2f ms | JNI-Tomasulo=%7.2f ms (%4.2fx, sq=%d) | max_err=%.1e | %s%n",
                label, javaMs, oodMs, javaMs / oodMs, stats[1], maxErr, ok ? "[EXACT]" : "[FAIL]");
        if (!ok) System.exit(1);
    }

    public static void main(String[] args) {
        String libPath = (args.length > 0) ? args[0] : Path.of("libood_engine.so").toAbsolutePath().toString();
        System.load(libPath);
        System.out.println("=== Minecraft Entity-Tick JNI Offload (Java Seq vs libood v0.9.5 Zero-Copy Tomasulo) ===");
        // Warmup JIT & JNI pool
        runCase("Warmup (20% Mob Farm)", 4096, 8000, 20, 80);
        System.out.println("--- Measured (N=80,000 entity interactions, 4096 entities, 120 iters/op) ---");
        runCase("0%  Conflict (Sparse)",   4096, 80000,   0, 120);
        runCase("5%  Conflict (MC World)", 4096, 80000,   5, 120);
        runCase("20% Conflict (Mob Farm)", 4096, 80000,  20, 120);
        runCase("50% Conflict (Hot Spot)", 4096, 80000,  50, 120);
        runCase("100% Conflict (Pure RAW)",4096, 40000, 100, 120);
        System.out.println("ALL MINECRAFT JNI TOMASULO TESTS PASSED!");
    }
}
