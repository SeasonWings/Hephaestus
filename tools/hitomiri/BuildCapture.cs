using System;
using System.IO;
using Hitomiri.Unity;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace Hephaestus.Validation
{
    public static class BuildCapture
    {
        public static void Build()
        {
            if (EditorUserBuildSettings.activeBuildTarget != BuildTarget.StandaloneWindows64)
                throw new InvalidOperationException("Use -buildTarget Win64.");
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var catalog = AssetDatabase.LoadAssetAtPath<ContentCatalog>("Assets/HITOMIRI/Content/Catalog.asset");
            if (catalog == null || catalog.JudgmentRules == null)
                throw new InvalidOperationException("Missing normal play judgment rules.");
            const string rules = "Assets/Resources/HephaestusRules.txt";
            Directory.CreateDirectory("Assets/Resources");
            File.WriteAllText(rules, catalog.JudgmentRules.text);
            AssetDatabase.ImportAsset(rules, ImportAssetOptions.ForceSynchronousImport);
            const string path = "Assets/HephaestusProof.unity";
            if (!EditorSceneManager.SaveScene(scene, path)) throw new InvalidOperationException("Cannot save test scene.");
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.StandaloneWindows64, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneWindows64, new[] { GraphicsDeviceType.Direct3D11 });
            var result = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
                scenes = new[] { path }, locationPathName = "Builds/Capture/HITOMIRI.exe",
                target = BuildTarget.StandaloneWindows64, options = BuildOptions.None
            });
            if (result.summary.result != BuildResult.Succeeded || result.summary.totalErrors != 0)
                throw new InvalidOperationException("Failed to build probe.");
            Debug.Log("HITOMIRI field probe built.");
        }
    }
}
