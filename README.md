# ComfyUI-PaintingByColors

Create a painting-by-colors image from an image
![Overview.png](assets/Overview.png)
> [!NOTE]
> This projected was created with a [cookiecutter](https://github.com/Comfy-Org/cookiecutter-comfy-extension) template.
> It helps you start writing custom nodes without worrying about the Python setup.

## Quickstart

1. Install [ComfyUI](https://docs.comfy.org/get_started).
1. Install [ComfyUI-Manager](https://github.com/ltdrdata/ComfyUI-Manager)
1. Look up this extension in ComfyUI-Manager. If you are installing manually, clone this repository under
   `ComfyUI/custom_nodes`.
1. Restart ComfyUI.

Or manually by:

```bash
# Inside your ComfyUI root directory
cd custom_nodes
git clone https://github.com/your-name/comfyui-paint-by-numbers
pip install torch numpy pillow scikit-learn opencv-python scipy
```

# Features

- Use arbitrary #RRGGBB values of colors you have lying around at home, so you don't have to go buy new colors.
  Paint names are supported too: one color per line, e.g. `#E53935 Cadmium Red`.
- _Paint by Numbers Preprocessor: K-Mean_ flattens colours with K-Means (or snaps them to your Hex Color Stack),
  optional bilateral smoothing, border smoothing and small-region cleanup. The output only ever contains palette colors.
- _Paint by Numbers: Lineart from Regions_ draws lines exactly on the borders between color regions, so you don't need
  an external lineart model (every numbered region is closed).
- _Paint by Numbers: Calculate numbers_ places each number at the most interior point of its region, shrinks numbers
  that would not fit, and outputs a printable palette sheet plus a `palette` for the legend node.
  `numbering = hex_stack_order` keeps every paint's number equal to its line in the Hex Color Stack.
- _Paint by Numbers: overlay Numbers_ pastes calculated numbers on a lineart.
- _Paint by Numbers: Color Legend_ draws the colors you need (number, swatch, hex code, paint name) into one of the four
  corners or at a custom x/y position. `extend_canvas` grows the image so the legend never covers the picture.
- _Paint by Numbers Preprocessor: Advanced (OKLab / SOM)_ - the recommended preprocessor (see below).
- _Paint by Numbers: Paint Mixer_ adds colors you can mix from your own paints (e.g. 1:1, 1:3, 3:1 of every pair),
  predicted with a Kubelka-Munk pigment model (blue + yellow = green, not grey). The recipe ("Red + White (1:3)")
  shows up in the color guide and the legend.

# Usage

1. Load Image.
2. Resize Image. Too big images will take longer to compute. I recommend up to 3000px for the longest side.
3. (optional) fill in the "Hex Color Stack" with the colors you have lying around at home.
4. "Paint by Numbers Preprocessor: K-Mean" reduces the amount of colors to either the specified amount or the
   colors of the Hex Stack that fit the image best. I recommend putting white in the Stacker too (since most paper is
   white).
5. Create the lineart: either "Paint by Numbers: Lineart from Regions" (recommended) or any external lineart converter
   (e.g. the ControlNet ones, inverted).
6. Put the preprocessed image (and optionally the lineart and hex stack) into "Paint by Numbers: Calculate numbers".
   It outputs `numbers_image` (all numbers on white), a `color_palette` sheet and a `palette`.
7. Combine the lineart and the numbers_image with "Paint by Numbers: overlay Numbers".
8. (optional) Connect the result and the `palette` to "Paint by Numbers: Color Legend" to print the needed colors into
   a corner of the template.

## Best results

```
Hex Color Stack -> Paint Mixer -> Preprocessor: Advanced -> Lineart from Regions -> Calculate numbers -> overlay Numbers -> Color Legend
                        |_______________________________________________________________^ (hex_stack)
```

- Connect the **Paint Mixer's** `hex_stack` to *both* the Advanced preprocessor and Calculate numbers.
- Preprocessor: Advanced with `num_colors` 20-30. Calculate numbers with `numbering = similar_colors_adjacent`.

What the Advanced preprocessor does differently:

| Step | K-Mean preprocessor | Advanced |
|---|---|---|
| Color distance | RGB | OKLab (perceptual); paints matched with hue priority (`paint_lightness_weight`) |
| Palette (no hex stack) | K-means | K-means or a **self-organizing map** (Kohonen, batch-trained 1-D chain) |
| Choosing paints from a stack | usage score | best-fit selection: the set of paints with the least total color error |
| Small but vivid colors | lost to big areas | `rare_color_boost` (raise to ~0.6 for small vivid details like eyes) |
| Small regions | filled from the nearest pixels | merged into the most *similar* neighbour; distinct details (mouth lines, highlights) are kept |
| Region connectivity | 8-connected (leaves tiny diagonal specks) | 4-connected, same as the numbering, so every region can be numbered |

Measured on `assets/Original_image.png` (mean / 95th percentile color error in OKLab x100, lower is better; regions
below 50 px cannot hold a number):

| Setup | mean | p95 | regions < 50 px |
|---|---|---|---|
| K-Mean preprocessor + 21-paint stack (example workflow settings) | 13.1 | 26.4 | 1309 |
| Advanced + same 21 paints | 11.8 | 22.9 | 0 |
| Advanced + Paint Mixer (24 colors, all mixed from the same 21 paints) | 5.5 | 12.6 | 0 |
| K-Mean preprocessor, 16 free colors | 5.0 | 15.2 | 1609 |
| Advanced, 16 free colors, SOM | 4.7 | 11.6 | 0 |

Calculate numbers also guarantees a number in every region that is at least `min_region_size` pixels (thin regions
used to disappear under the line mask), keeps every paint of a hex stack separate (no merging when more paints are
used than `num_colors`), and treats images with up to 64 colors as already quantized.

Example Workflow (with embedded workflow):
![workflow.png](example_workflows/workflow.png)

## Example
1. Original Image: ![Original_image.png](assets/Original_image.png)
2. Paint by Numbers Preprocessor: K-Mean ![Preprocessed.png](assets/Preprocessed.png)
3. Lineart: ![lineart.png](assets/lineart.png)
4. Numbers Image: ![numbers_image.png](assets/numbers_image.png)
5. numbers overlayed onto the lineart: ![lineart_with_numbers.png](assets/lineart_with_numbers.png)
6. numbers overlayed onto the k-mean: ![fully_colored_and_numbered_image.png](assets/fully_colored_and_numbered_image.png)



## Develop

To install the dev dependencies and pre-commit (will run the ruff hook), do:

```bash
cd paintingbycolors
pip install -e .[dev]
pre-commit install
```

The `-e` flag above will result in a "live" install, in the sense that any changes you make to your node extension will
automatically be picked up the next time you run ComfyUI.

## Tests

Unit tests live in `tests/`. Run them with:

```bash
cd tests
python -m pytest
```

## Publishing to Registry

If you wish to share this custom node with others in the community, you can publish it to the registry. We've already
auto-populated some fields in `pyproject.toml` under `tool.comfy`, but please double-check that they are correct.

You need to make an account on https://registry.comfy.org and create an API key token.

- [ ] Go to the [registry](https://registry.comfy.org). Login and create a publisher id (everything after the `@` sign
  on your registry profile).
- [ ] Add the publisher id into the pyproject.toml file.
- [ ] Create an api key on the Registry for publishing from
  Github. [Instructions](https://docs.comfy.org/registry/publishing#create-an-api-key-for-publishing).
- [ ] Add it to your Github Repository Secrets as `REGISTRY_ACCESS_TOKEN`.

A Github action will run on every git push. You can also run the Github action manually. Full
instructions [here](https://docs.comfy.org/registry/publishing). Join our [discord](https://discord.com/invite/comfyorg)
if you have any questions!

