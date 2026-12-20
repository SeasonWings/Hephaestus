// Local-only capture scene for the HITOMIRI Windows player. The field and shaders are unmodified.
#if UNITY_STANDALONE_WIN
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Hitomiri.Core;
using Hitomiri.Reverie;
using Hitomiri.Reverie.Unity;
using Hitomiri.Unity;
using UnityEngine;
using UnityEngine.Rendering;

namespace Hephaestus.Validation
{
    public sealed class HephaestusCapture : MonoBehaviour
    {
        [Serializable] public class Batch { public Request[] jobs; }
        [Serializable] public class Request
        {
            public string chart, output;
            public double speed;
            public double[] seconds;
            public bool masks;
        }
        [Serializable] public class Result
        {
            public string engine, device, api, pipeline, chart;
            public int firstFrame, lastFrame, slides, air, traces, frames, width, height;
            public int judgmentHz, judgments, judged, crushActions;
            public bool songEffectClock;
            public double speed;
            public double[] seconds;
        }

        private Camera fieldCamera;
        private Canvas canvas;
        private FieldGraphic field;
        private JudgmentEngine engine;
        private int nextTick;
        private const int JudgmentHz = 60;
        private ReverieCompositor compositor;
        private RenderTexture surface;
        private Texture2D readback;
        private string failure;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Boot()
        {
            if (Array.IndexOf(Environment.GetCommandLineArgs(), "-transcription-jobs") < 0) return;
            new GameObject("Hephaestus frame capture").AddComponent<HephaestusCapture>();
        }

        private IEnumerator Start()
        {
            Application.logMessageReceived += CollectError;
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            var run = RenderBatch();
            while (true)
            {
                bool next;
                try { next = run.MoveNext(); }
                catch (Exception e) { failure = e.ToString(); break; }
                if (!next || failure != null) break;
                yield return run.Current;
            }
            Application.logMessageReceived -= CollectError;
            if (failure != null) Debug.LogError(failure);
            Application.Quit(failure == null ? 0 : 2);
        }

        private void CollectError(string message, string stack, LogType type)
        {
            if (type == LogType.Error || type == LogType.Assert || type == LogType.Exception)
                failure = message + "\n" + stack;
        }

        private IEnumerator RenderBatch()
        {
            var args = Environment.GetCommandLineArgs();
            string path = args[Array.IndexOf(args, "-transcription-jobs") + 1];
            var batch = JsonUtility.FromJson<Batch>(File.ReadAllText(path));
            if (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Direct3D11)
                throw new InvalidOperationException("Expected a D3D11 player.");
            var assets = Resources.Load<OriginalFieldAssets>("OriginalFieldAssets");
            if (assets == null) throw new InvalidOperationException("Missing bundled field assets.");
            // Resolve the normal bundled skins once. Do not open a personal theme or library.
            var skins = (Dictionary<string, Texture2D>)typeof(FieldGraphic).GetField(
                "skins", BindingFlags.Static | BindingFlags.NonPublic).GetValue(null);
            foreach (var skin in assets.Textures) skins[skin.Name] = skin.Texture;
            foreach (var job in batch.jobs)
            {
                if (job.seconds == null || job.seconds.Length == 0 || job.speed <= 0 ||
                    double.IsInfinity(job.speed) || double.IsNaN(job.speed))
                    throw new ArgumentException("Missing time samples or speed.");
                for (int i = 0; i < job.seconds.Length; ++i)
                    if (double.IsNaN(job.seconds[i]) || double.IsInfinity(job.seconds[i]) ||
                        job.seconds[i] > int.MaxValue / JudgmentHz ||
                        (i > 0 && job.seconds[i] < job.seconds[i-1]))
                        throw new InvalidOperationException("Expected chronological capture times.");
                Directory.CreateDirectory(job.output);
                var chart = UgcParser.Parse(File.ReadAllText(job.chart));
                var info = new Result {
                    engine = Application.unityVersion, device = SystemInfo.graphicsDeviceName,
                    api = SystemInfo.graphicsDeviceType.ToString(),
                    pipeline = GraphicsSettings.currentRenderPipeline?.name ?? "Built-in",
                    chart = Path.GetFileName(job.chart), speed = job.speed, seconds = job.seconds,
                    slides = chart.Notes.Count(m => m.Kind == NoteKind.Slide),
                    air = chart.Notes.Count(m => m.IsAir),
                    traces = chart.Notes.Count(m => m.Kind == NoteKind.AirCrush),
                    firstFrame = Time.frameCount
                };
                Debug.Log("Capture " + job.output + " slides=" + info.slides + " air=" + info.air + " traces=" + info.traces);
                CreateField(chart, job.speed);
                info.judgmentHz = JudgmentHz;
                info.songEffectClock = true;
                info.judgments = engine.Score.Total;
                info.crushActions = engine.AirHeads
                    .Where(h => h.Motion.Kind == NoteKind.AirCrush)
                    .Sum(h => h.Pieces.Count(p => NativeAirChart.Scores(NoteKind.AirCrush, p)));
                double timeout = Time.realtimeSinceStartupAsDouble + 60;
                while (field.SceneLoading)
                {
                    if (Time.realtimeSinceStartupAsDouble > timeout) throw new TimeoutException("Loading the playfield.");
                    yield return null;
                }
                yield return null;
                Draw(job.seconds[0]); // Discard shader and composition warm-up frames.
                yield return null;
                for (int i = 0; i < job.seconds.Length; ++i)
                {
                    Draw(job.seconds[i]);
                    var target = compositor.Framebuffer;
                    if (target == null) throw new InvalidOperationException("No framebuffer.");
                    if (readback == null)
                        readback = new Texture2D(target.width, target.height, TextureFormat.RGB24, false, true);
                    var prev = RenderTexture.active;
                    try {
                        RenderTexture.active = target;
                        readback.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0, false);
                        readback.Apply(false);
                        File.WriteAllBytes(Path.Combine(job.output, i.ToString("D5") + ".png"), readback.EncodeToPNG());
                    }
                    finally { RenderTexture.active = prev; }
                    if (job.masks) MeasureCoverage(i, job.output, assets);
                    info.frames++;
                    yield return null;
                }
                info.width = readback.width;
                info.height = readback.height;
                info.judged = engine.Score.Judged;
                info.lastFrame = Time.frameCount;
                if (info.firstFrame >= info.lastFrame) throw new InvalidOperationException("Frame clock did not advance.");
                File.WriteAllText(Path.Combine(job.output, "capture.json"), JsonUtility.ToJson(info, true));
                Destroy(canvas.gameObject);
                Destroy(fieldCamera.gameObject);
                Destroy(readback);
                surface.Release();
                Destroy(surface);
                yield return null;
            }
        }

        private void CreateField(Chart chart, double speed)
        {
            const int width = 1280, height = 720;
            fieldCamera = new GameObject("Field camera").AddComponent<Camera>();
            fieldCamera.tag = "MainCamera";
            fieldCamera.enabled = false;
            fieldCamera.cullingMask = 1 << 30;
            fieldCamera.clearFlags = CameraClearFlags.SolidColor;
            fieldCamera.backgroundColor = Color.black;
            fieldCamera.orthographic = true;
            fieldCamera.orthographicSize = height / 2;
            fieldCamera.nearClipPlane = .1f;
            fieldCamera.farClipPlane = 100;
            fieldCamera.allowHDR = fieldCamera.allowMSAA = false;
            surface = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
            surface.Create();
            fieldCamera.targetTexture = surface;
            canvas = new GameObject("Field canvas", typeof(RectTransform), typeof(Canvas)).GetComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceCamera;
            canvas.worldCamera = fieldCamera;
            canvas.planeDistance = 1;
            var view = new GameObject("Field view", typeof(RectTransform)).AddComponent<ReverieView>();
            view.transform.SetParent(canvas.transform, false);
            view.AutomaticTime = false;
            typeof(ReverieView).GetProperty("Document").SetValue(view, new RsbDocument { Width = width, Height = height });
            compositor = ReverieCompositor.For(canvas);
            compositor.enabled = false;
            compositor.Register(view);
            var rect = new GameObject("Field", typeof(RectTransform)).GetComponent<RectTransform>();
            rect.SetParent(canvas.transform, false);
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = rect.offsetMax = Vector2.zero;
            Canvas.ForceUpdateCanvases();
            field = rect.gameObject.AddComponent<FieldGraphic>();
            field.enabled = false;
            field.Speed = speed;
            field.ResetField(chart);
            // As in GameShell.AttachRunEngine, bind the hydrated note lists.
            // In particular, C blocks can have intermediate actions that
            // never appear as explicit control points in the UGC text.
            var rules = Resources.Load<TextAsset>("HephaestusRules");
            if (rules == null) throw new InvalidOperationException("No judgment windows.");
            var windows = new JudgmentWindows(rules.text);
            engine = new JudgmentEngine(chart, windows, retainedGroundShort: true, retainedNativeAir: true);
            engine.PrepareForPlay();
            nextTick = 0;
            field.BindGroundStates(engine.GroundHeads, windows.Get("long.limitJcr", 3.0/60));
            field.BindAirStates(engine.AirHeads);
            field.Score = engine.Score;
            compositor.BackgroundCamera = fieldCamera;
        }

        // A second pass temporarily withholds a single draw family. Its absolute RGB
        // difference from the untouched frame isolates even thin, semi-transparent lines.
        private void MeasureCoverage(int index, string output, OriginalFieldAssets assets)
        {
            var full = readback.GetRawTextureData();
            var coverage = new byte[full.Length];
            var layers = field.GetComponentsInChildren<OriginalFieldLayer>(true);
            var body = assets.Texture("txSlideBg");
            var trace = assets.Texture("txAirTrace");
            if (body == null || trace == null) throw new InvalidOperationException("Missing field textures.");
            int Group(OriginalFieldLayer layer)
            {
                if (layer.Texture == trace) return 2;
                if (layer.Texture == body || layer.name.StartsWith("Native slide ", StringComparison.Ordinal)) return 0;
                if (layer.name.StartsWith("Original AIR ", StringComparison.Ordinal) ||
                    layer.name.StartsWith("Original long AIR ", StringComparison.Ordinal) ||
                    layer.name == "AIR notes") return 1;
                return -1;
            }
            byte[] Pixels()
            {
                compositor.RenderNow();
                var previous = RenderTexture.active;
                try
                {
                    RenderTexture.active = compositor.Framebuffer;
                    readback.ReadPixels(new Rect(0, 0, readback.width, readback.height), 0, 0, false);
                    return readback.GetRawTextureData();
                }
                finally { RenderTexture.active = previous; }
            }
            for (int g = 0; g < 3; ++g)
            {
                var selected = layers.Where(q => q.Indices.Count > 0 && Group(q) == g)
                    .ToDictionary(q => q, q => q.Indices.ToArray());
                if (selected.Count == 0) continue;
                byte[] without;
                try
                {
                    foreach (var layer in selected.Keys) layer.Indices.Clear();
                    without = Pixels();
                }
                finally
                {
                    foreach (var saved in selected) saved.Key.Indices.AddRange(saved.Value);
                }
                for (int i = 0; i < full.Length; i += 3)
                {
                    int dr = Math.Abs(full[i] - without[i]);
                    int dg = Math.Abs(full[i + 1] - without[i + 1]);
                    int db = Math.Abs(full[i + 2] - without[i + 2]);
                    coverage[i + g] = (byte)Math.Max(dr, Math.Max(dg, db));
                }
            }
            if (index == 0 && !full.SequenceEqual(Pixels()))
                throw new InvalidOperationException("Framebuffer changed after restoring the draw list.");
            readback.LoadRawTextureData(coverage);
            readback.Apply(false);
            File.WriteAllBytes(Path.Combine(output, index.ToString("D5") + ".mask.png"), readback.EncodeToPNG());
        }

        private void Draw(double seconds)
        {
            // Chart confirmation footage has no input. Advance continuously,
            // including every game tick between nonconsecutive samples.
            while ((double)nextTick / JudgmentHz <= seconds)
            {
                double stamp = (double)nextTick / JudgmentHz;
                engine.Advance(stamp, new InputFrame(), frameDelta: 1.0 / JudgmentHz);
                // ResetField clears any earlier override. Let the AIR guide
                // and other fades follow song time, independent of PNG I/O.
                field.EffectTimeOverride = stamp;
                field.RenderAt(stamp);
                ++nextTick;
            }
            field.EffectTimeOverride = seconds;
            field.RenderAt(seconds);
            foreach (var node in canvas.GetComponentsInChildren<Transform>(true)) node.gameObject.layer = 30;
            foreach (var layer in field.GetComponentsInChildren<OriginalFieldLayer>(true)) layer.Refresh();
            Canvas.ForceUpdateCanvases();
            compositor.RenderNow();
        }
    }
}
#endif

