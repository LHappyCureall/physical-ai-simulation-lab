# Maintaining the English site

[Site source](../web/) · [Reuse](REUSE.md) · [Contributing](../CONTRIBUTING.md)

The site is static. Open `web/index.html` locally or serve the directory with `python -m http.server 8000 --bind 127.0.0.1 --directory web`. No third-party scripts, build system or analytics are required.

## V56 evidence

The two silent hero films are the original V56 side camera from Low 000 and High 000. The comparison section links the annotated versions and two recorded-state replays selected by outcome. See the [film notes](TERMINAL_VIDEO.md) and [reproduction guide](TERMINAL_REPRODUCE.md). Rebuild the raw clips with `python -m tools.terminal_site --studio` on the capture host. Run `python -m tools.terminal_site` after auditing all 256 main and ablation trials. The script checks final metrics, exports checkpoint geometry to `web/scenes.js`, packages the review ZIP, and copies the two comparative films.

Check Low 000 at pushes four and five. The target error for V56 should change from 10.89 to 3.82 mm. Selecting a film also selects its layout. On High 012 the challenger misses the goal. The V52 viewer retains its original `#results` permalink and V56 uses `#terminal`.

## Earlier evidence

The older `low.mp4` and `high.mp4` clips are from the V48 studio camera on the first held-out layout in each friction group. See [V48](RETURN.md) for the corresponding annotated films. The source sequence runs at 15 frames per simulated second. After a fresh capture, use the matching `frames/00072.jpg` as the poster. Encode each numbered JPEG sequence with the following settings in the capture directory, substituting the group name for the output.

```sh
ffmpeg -framerate 15 -i frames/%05d.jpg -an -vcodec libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart high.mp4
```

Regenerate `web/trials.js` from the [Franka starter](../examples/franka/README.md) with `python -m tools.site_data`. Each row contains a layout ID, then final XY error and peak neighbor motion for V46 and V48, in millimeters. The browser evaluates both inequalities at full precision. Changing the slider rescores fixed actions. It does not rerun the controller.

Before publishing, run `python -B -m tools.community_check`. Check both clips on desktop and mobile. At 21 mm the sensitivity result should be 46/104 and 34/104. Resetting should restore 46/104 and 33/104.

## Publish

GitHub Pages serves the root of the dedicated `gh-pages` branch. The branch contains the files under `web/` only. All other links point to the project on GitHub. After reviewing and pushing the source on main, publish its subtree from the repository root.

```sh
git subtree push --prefix=web origin gh-pages
```

If Git rejects a non-fast-forward update, inspect the remote history before proceeding. Check the published HTML, assets and bundle downloads after deployment.
