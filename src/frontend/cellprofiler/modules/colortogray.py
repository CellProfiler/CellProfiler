"""
ColorToGray
===========

**ColorToGray** converts an image with multiple color channels to one or more
grayscale images.

This module converts color and channel-stacked
images to grayscale. All channels can be merged into one grayscale image
(*Combine*), or each channel can be extracted into a separate grayscale image
(*Split*). If you use *Combine*, the relative weights you provide allow
adjusting the contribution of the colors relative to each other.
Note that all **Identify** modules require grayscale images.

|

============ ============ ===============
Supports 2D? Supports 3D? Respects masks?
============ ============ ===============
YES          NO           NO
============ ============ ===============

See also
^^^^^^^^

See also **GrayToColor**.
"""

import re

import numpy
from cellprofiler_core.image import Image
from cellprofiler_core.module import Module
from cellprofiler_core.setting import Binary
from cellprofiler_core.setting import HiddenCount
from cellprofiler_core.setting import SettingsGroup
from cellprofiler_core.setting import ValidationError
from cellprofiler_core.setting.choice import Choice
from cellprofiler_core.setting.do_something import DoSomething
from cellprofiler_core.setting.do_something import RemoveSettingButton
from cellprofiler_core.setting.subscriber import ImageSubscriber
from cellprofiler_core.setting.text import Float
from cellprofiler_core.setting.text import ImageName
from cellprofiler_core.setting.text import Integer
from cellprofiler_library.modules._colortogray import color_to_gray
from cellprofiler_library.opts.colortogray import (
    ConversionMethod,
    ImageChannelType,
    Channel,
)


SLOT_CHANNEL_COUNT = 19
SLOT_FIXED_COUNT = 20
SLOTS_PER_CHANNEL = 3
SLOT_CHANNEL_CHOICE = 0


class ColorToGray(Module):
    module_name = "ColorToGray"
    variable_revision_number = 4
    category = "Image Processing"
    channel_names = ["Red: 1", "Green: 2", "Blue: 3", "Alpha: 4"]

    def create_settings(self):
        self.image_name = ImageSubscriber(
            "Select the input image",
            "None",
            doc="""Select the multichannel image you want to convert to grayscale.""",
        )

        self.combine_or_split = Choice(
            "Conversion method",
            [ConversionMethod.COMBINE, ConversionMethod.SPLIT],
            doc="""\
How do you want to convert the color image?

-  *{SPLIT}:* Splits the channels of a color
   image (e.g., red, green, blue) into separate grayscale images.
-  *{COMBINE}:* Converts a color image to a grayscale image by
   combining channels together (e.g., red, green, blue).""".format(
                **{
                    "SPLIT": ConversionMethod.SPLIT.value,
                    "COMBINE": ConversionMethod.COMBINE.value,
                }
            ),
        )

        self.rgb_or_channels = Choice(
            "Image type",
            [ImageChannelType.RGB, ImageChannelType.HSV, ImageChannelType.CHANNELS],
            doc="""\
This setting provides three options to choose from:

-  *{CH_RGB}:* The RGB (red, green, blue) color space is the typical
   model in which color images are stored. Choosing this option will
   split the image into red, green, and blue component images.
-  *{CH_HSV}:* The HSV (hue, saturation, value) color space is based
   on color characteristics such as tint, shade, and tone.
   Choosing this option will split the image into the hue,
   saturation, and value component images.
-  *{CH_CHANNELS}:* Many images contain color channels other than RGB
   or HSV. For instance, GIF and PNG formats can have an alpha
   channel that encodes transparency. TIF formats can have an arbitrary
   number of channels which represent pixel measurements made by
   different detectors, filters or lighting conditions. This setting
   allows you to handle a more complex model for images that
   have more than three channels.""".format(
                **{
                    "CH_RGB": ImageChannelType.RGB.value,
                    "CH_HSV": ImageChannelType.HSV.value,
                    "CH_CHANNELS": ImageChannelType.CHANNELS.value,
                }
            ),
        )

        # The following settings are used for the combine option
        self.grayscale_name = ImageName(
            "Name the output image",
            "OrigGray",
            doc="""\
*(Used only when combining channels)*

Enter a name for the resulting grayscale image.""",
        )

        self.red_contribution = Float(
            "Relative weight of the red channel",
            1,
            0,
            doc="""\
*(Used only when combining channels)*

Relative weights: If all relative weights are equal, all three colors
contribute equally in the final image. To weight colors relative to each
other, increase or decrease the relative weights.""",
        )

        self.green_contribution = Float(
            "Relative weight of the green channel",
            1,
            0,
            doc="""\
*(Used only when combining channels)*

Relative weights: If all relative weights are equal, all three colors
contribute equally in the final image. To weight colors relative to each
other, increase or decrease the relative weights.""",
        )

        self.blue_contribution = Float(
            "Relative weight of the blue channel",
            1,
            0,
            doc="""\
*(Used only when combining channels)*

Relative weights: If all relative weights are equal, all three colors
contribute equally in the final image. To weight colors relative to each
other, increase or decrease the relative weights.""",
        )

        # The following settings are used for the split RGB option
        self.use_red = Binary(
            "Convert red to gray?",
            True,
            doc="""\
*(Used only when splitting RGB images)*

Select *"Yes"* to extract the red channel to grayscale. Otherwise, the
red channel will be ignored.
"""
            % globals(),
        )

        self.red_name = ImageName(
            "Name the output image",
            "OrigRed",
            doc="""\
*(Used only when splitting RGB images)*

Enter a name for the resulting grayscale image coming from the red channel.""",
        )

        self.use_green = Binary(
            "Convert green to gray?",
            True,
            doc="""\
*(Used only when splitting RGB images)*

Select *"Yes"* to extract the green channel to grayscale. Otherwise, the
green channel will be ignored.
"""
            % globals(),
        )

        self.green_name = ImageName(
            "Name the output image",
            "OrigGreen",
            doc="""\
*(Used only when splitting RGB images)*

Enter a name for the resulting grayscale image coming from the green channel.""",
        )

        self.use_blue = Binary(
            "Convert blue to gray?",
            True,
            doc="""\
*(Used only when splitting RGB images)*

Select *"Yes"* to extract the blue channel to grayscale. Otherwise, the
blue channel will be ignored.
"""
            % globals(),
        )

        self.blue_name = ImageName(
            "Name the output image",
            "OrigBlue",
            doc="""\
*(Used only when splitting RGB images)*

Enter a name for the resulting grayscale image coming from the blue channel.""",
        )

        # The following settings are used for the split HSV option
        self.use_hue = Binary(
            "Convert hue to gray?",
            True,
            doc="""\
*(Used only when splitting HSV images)*

Select *"Yes"* to extract the hue to grayscale. Otherwise, the hue
will be ignored.
"""
            % globals(),
        )

        self.hue_name = ImageName(
            "Name the output image",
            "OrigHue",
            doc="""\
*(Used only when splitting HSV images)*

Enter a name for the resulting grayscale image coming from the hue.""",
        )

        self.use_saturation = Binary(
            "Convert saturation to gray?",
            True,
            doc="""\
*(Used only when splitting HSV images)*

Select *"Yes"* to extract the saturation to grayscale. Otherwise, the
saturation will be ignored.
"""
            % globals(),
        )

        self.saturation_name = ImageName(
            "Name the output image",
            "OrigSaturation",
            doc="""\
*(Used only when splitting HSV images)*

Enter a name for the resulting grayscale image coming from the saturation.""",
        )

        self.use_value = Binary(
            "Convert value to gray?",
            True,
            doc="""\
*(Used only when splitting HSV images)*

Select *"Yes"* to extract the value to grayscale. Otherwise, the
value will be ignored.
"""
            % globals(),
        )

        self.value_name = ImageName(
            "Name the output image",
            "OrigValue",
            doc="""\
*(Used only when splitting HSV images)*

Enter a name for the resulting grayscale image coming from the value.""",
        )

        # The alternative model:
        self.channels = []
        self.add_channel(False)
        self.channel_button = DoSomething("", "Add another channel", self.add_channel)

        self.channel_count = HiddenCount(self.channels, "Channel count")

    def add_channel(self, can_remove=True):
        """Add another channel to the channels list"""
        group = SettingsGroup()
        group.can_remove = can_remove
        group.append(
            "channel_choice",
            Integer(
                text="Channel number",
                value=len(self.channels) + 1,
                minval=1,
                doc="""\
*(Used only when splitting images)*

This setting chooses a channel to be processed. For example, *1*
is the first
channel in a .TIF or the red channel in a traditional image file.
*2* and *3* are the second and third channels of a TIF or
the green and blue channels in other formats. *4* is the
transparency channel for image formats that support transparency and is
channel # 4 for a .TIF file. **ColorToGray** will fail to process an
image if you select a channel that is not supported by that image, for
example, “5” for a three-channel .PNG file.""",
            ),
        )

        group.append(
            "contribution",
            Float(
                "Relative weight of the channel",
                1,
                0,
                doc="""\
*(Used only when combining channels)*

Relative weights: If all relative weights are equal, all three colors
contribute equally in the final image. To weight colors relative to each
other, increase or decrease the relative weights.""",
            ),
        )

        group.append(
            "image_name",
            ImageName(
                "Image name",
                value="Channel%d" % (len(self.channels) + 1),
                doc="""\
*(Used only when splitting images)*

Select the name of the output grayscale image.""",
            ),
        )

        if group.can_remove:
            group.append(
                "remover",
                RemoveSettingButton("", "Remove this channel", self.channels, group),
            )
        self.channels.append(group)

    def visible_settings(self):
        """Return either the "combine" or the "split" settings"""
        vv = [self.image_name, self.combine_or_split]
        if self.should_combine():
            vv += [self.grayscale_name, self.rgb_or_channels]
            if self.rgb_or_channels in (ImageChannelType.RGB, ImageChannelType.HSV):
                vv.extend(
                    [
                        self.red_contribution,
                        self.green_contribution,
                        self.blue_contribution,
                    ]
                )
            else:
                for channel in self.channels:
                    vv += [channel.channel_choice, channel.contribution]
                    if channel.can_remove:
                        vv += [channel.remover]
                vv += [self.channel_button]
        else:
            vv += [self.rgb_or_channels]
            if self.rgb_or_channels == ImageChannelType.RGB:
                for v_use, v_name in (
                    (self.use_red, self.red_name),
                    (self.use_green, self.green_name),
                    (self.use_blue, self.blue_name),
                ):
                    vv.append(v_use)
                    if v_use.value:
                        vv.append(v_name)
            elif self.rgb_or_channels == ImageChannelType.HSV:
                for v_use, v_name in (
                    (self.use_hue, self.hue_name),
                    (self.use_saturation, self.saturation_name),
                    (self.use_value, self.value_name),
                ):
                    vv.append(v_use)
                    if v_use.value:
                        vv.append(v_name)
            elif self.rgb_or_channels == ImageChannelType.CHANNELS:
                for channel in self.channels:
                    vv += [channel.channel_choice, channel.image_name]
                    if channel.can_remove:
                        vv += [channel.remover]
                vv += [self.channel_button]
            else:
                raise ValueError(f"Unknown RGB/HSV type: {self.rgb_or_channels}")
        return vv

    def settings(self):
        """Return all of the settings in a consistent order"""
        return [
            self.image_name,
            self.combine_or_split,
            self.rgb_or_channels,
            self.grayscale_name,
            self.red_contribution,
            self.green_contribution,
            self.blue_contribution,
            self.use_red,
            self.red_name,
            self.use_green,
            self.green_name,
            self.use_blue,
            self.blue_name,
            self.use_hue,
            self.hue_name,
            self.use_saturation,
            self.saturation_name,
            self.use_value,
            self.value_name,
            self.channel_count,
        ] + sum(
            [
                [channel.channel_choice, channel.contribution, channel.image_name]
                for channel in self.channels
            ],
            [],
        )

    def should_combine(self):
        """True if we are supposed to combine RGB to gray"""
        return self.combine_or_split == ConversionMethod.COMBINE

    def should_split(self):
        """True if we are supposed to split each color into an image"""
        return self.combine_or_split == ConversionMethod.SPLIT

    def validate_module(self, pipeline):
        """Test to see if the module is in a valid state to run

        Throw a ValidationError exception with an explanation if a module is not valid.
        Make sure that we output at least one image if split
        """
        if self.should_split():
            if (self.rgb_or_channels == ImageChannelType.RGB) and not any(
                [self.use_red.value, self.use_blue.value, self.use_green.value]
            ):
                raise ValidationError(
                    "You must output at least one of the color images when in split mode",
                    self.use_red,
                )
            if (self.rgb_or_channels == ImageChannelType.HSV) and not any(
                [self.use_hue.value, self.use_saturation.value, self.use_value.value]
            ):
                raise ValidationError(
                    "You must output at least one of the color images when in split mode",
                    self.use_hue,
                )

    def channels_and_contributions(self):
        """Return tuples of channel indexes and their relative contributions

        Used when combining channels to find the channels to combine
        """
        if self.rgb_or_channels in (ImageChannelType.RGB, ImageChannelType.HSV):
            return [
                (i, contribution.value)
                for i, contribution in enumerate(
                    (
                        self.red_contribution,
                        self.green_contribution,
                        self.blue_contribution,
                    )
                )
            ]

        return [
            (
                self.get_channel_idx_from_choice(channel.channel_choice.value),
                channel.contribution.value,
            )
            for channel in self.channels
        ]

    @staticmethod
    def get_channel_idx_from_choice(choice):
        """Convert one of the channel choice strings to a channel index

        choice - one of the strings from channel_choices or similar
                 (string ending in a one-based index)
        returns the zero-based index of the channel.
        """
        if type(choice) == int:
            return choice - 1
        else:
            return int(re.search("[0-9]+$", choice).group()) - 1

    def channels_and_image_names(self):
        """Return tuples of channel indexes and the image names for output"""
        if self.rgb_or_channels == ImageChannelType.RGB:
            rgb = (
                (self.use_red.value, self.red_name.value, Channel.RED.value),
                (self.use_green.value, self.green_name.value, Channel.GREEN.value),
                (self.use_blue.value, self.blue_name.value, Channel.BLUE.value),
            )
            return [
                (i, name, title)
                for i, (use_it, name, title) in enumerate(rgb)
                if use_it
            ]

        if self.rgb_or_channels == ImageChannelType.HSV:
            hsv = (
                (self.use_hue.value, self.hue_name.value, Channel.HUE.value),
                (
                    self.use_saturation.value,
                    self.saturation_name.value,
                    Channel.SATURATION.value,
                ),
                (self.use_value.value, self.value_name.value, Channel.VALUE.value),
            )
            return [
                (i, name, title)
                for i, (use_it, name, title) in enumerate(hsv)
                if use_it
            ]

        result = []
        for channel in self.channels:
            choice = channel.channel_choice.value
            channel_idx = self.get_channel_idx_from_choice(choice)
            if channel_idx < len(self.channel_names):
                channel_name = self.channel_names[channel_idx]
            else:
                channel_name = "Channel: " + str(choice)
            result.append((channel_idx, channel.image_name.value, channel_name))
        return result

    def run(self, workspace):
        """Run the module

        pipeline     - instance of cellprofiler_core.pipeline for this run
        workspace    - the workspace contains:
            image_set    - the images in the image set being processed
            object_set   - the objects (labeled masks) in this image set
            measurements - the measurements for this run
            frame        - display within this frame (or None to not display)
        """
        image = workspace.image_set.get_image(self.image_name.value, must_be_color=True)

        init_channels_and_contributions_fn = {
            ConversionMethod.COMBINE: lambda: list(
                zip(*self.channels_and_contributions())
            ),
            ConversionMethod.SPLIT: lambda: (None, None),
        }

        add_to_workspace_fn = {
            ConversionMethod.COMBINE: self.add_combined_image_to_workspace,
            ConversionMethod.SPLIT: self.add_split_image_to_workspace,
        }

        combine_or_split = self.combine_or_split.value

        channels, contributions = init_channels_and_contributions_fn[combine_or_split]()
        output = color_to_gray(
            image.pixel_data,
            self.rgb_or_channels.value,
            self.should_combine(),
            channels,
            contributions,
        )
        add_to_workspace_fn[combine_or_split](workspace, image, output)

    def display(self, workspace, figure):
        if self.should_combine():
            self.display_combine(workspace, figure)
        else:
            self.display_split(workspace, figure)

    def add_combined_image_to_workspace(self, workspace, parent_image, output_image):
        """
        Adds the combined image to the workspace
        """
        image = Image(output_image, parent_image=parent_image)
        workspace.image_set.add(self.grayscale_name.value, image)

        workspace.display_data.input_image = parent_image.pixel_data
        workspace.display_data.output_image = output_image

    def display_combine(self, workspace, figure):
        import matplotlib.cm

        input_image = workspace.display_data.input_image
        output_image = workspace.display_data.output_image
        figure.set_subplots((1, 2))
        figure.subplot_imshow_color(
            0, 0, input_image, title="Original image: %s" % self.image_name.value
        )
        figure.subplot_imshow(
            0,
            1,
            output_image,
            title="Grayscale image: %s" % self.grayscale_name.value,
            colormap=matplotlib.cm.Greys_r,
            sharexy=figure.subplot(0, 0),
        )

    def add_split_image_to_workspace(self, workspace, image, output_image):
        """
        Adds the split image to the workspace
        """
        input_image = image.pixel_data
        disp_collection = []
        for index, name, title in self.channels_and_image_names():
            workspace.image_set.add(
                name, Image(output_image[index], parent_image=image)
            )
            disp_collection.append([output_image, name])

        workspace.display_data.input_image = input_image
        workspace.display_data.disp_collection = disp_collection

    def display_split(self, workspace, figure):
        import matplotlib.cm

        input_image = workspace.display_data.input_image
        disp_collection = workspace.display_data.disp_collection
        ndisp = len(disp_collection)
        ncols = int(numpy.ceil((ndisp + 1) ** 0.5))
        subplots = (ncols, (ndisp // ncols) + 1)
        figure.set_subplots(subplots)
        figure.subplot_imshow_color(0, 0, input_image, title="Original image")

        for eachplot in range(ndisp):
            placenum = eachplot + 1
            figure.subplot_imshow(
                placenum % ncols,
                placenum // ncols,
                disp_collection[eachplot][0],
                title="%s" % (disp_collection[eachplot][1]),
                colormap=matplotlib.cm.Greys_r,
                sharexy=figure.subplot(0, 0),
            )

    def prepare_settings(self, setting_values):
        """Prepare the module to receive the settings

        setting_values - one string per setting to be initialized

        Adjust the number of channels to match the number indicated in
        the settings.
        """
        del self.channels[1:]
        nchannels = int(setting_values[SLOT_CHANNEL_COUNT])
        while len(self.channels) < nchannels:
            self.add_channel()

    def upgrade_settings(self, setting_values, variable_revision_number, module_name):
        if variable_revision_number == 1:
            #
            # Added rgb_or_channels at position # 2, added channel count
            # at end.
            #
            setting_values = (
                setting_values[:2]
                + [ImageChannelType.RGB]
                + setting_values[2:]
                + ["1", "Red: 1", "1", "Channel1"]
            )
            variable_revision_number = 2

        if variable_revision_number == 2:
            #
            # Added HSV settings
            #
            setting_values = (
                setting_values[:13]
                + ["Yes", "OrigHue", "Yes", "OrigSaturation", "Yes", "OrigValue"]
                + setting_values[13:]
            )
            variable_revision_number = 3

        if variable_revision_number < 4:
            #
            # Standardize the channel choices
            #
            setting_values = list(setting_values)
            nchannels = int(setting_values[SLOT_CHANNEL_COUNT])
            for i in range(nchannels):
                idx = SLOT_FIXED_COUNT + SLOT_CHANNEL_CHOICE + i * SLOTS_PER_CHANNEL
                channel_idx = self.get_channel_idx_from_choice(setting_values[idx])
                setting_values[idx] = channel_idx + 1
            variable_revision_number = 4

        return setting_values, variable_revision_number
