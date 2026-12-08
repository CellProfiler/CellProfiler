"""rules - code for parsing and applying rules from CPA"""

from difflib import SequenceMatcher
from rapidfuzz import process
import re

import numpy

from cellprofiler_core.module import Module
from cellprofiler_core.setting import Binary

FUZZY_FLOAT = 0.7  # We may eventually want to parametrize this with a setting, but let's not for now


class Rule(object):
    """Represents a single rule"""

    def __init__(
        self,
        object_name,
        feature,
        comparator,
        threshold,
        weights,
        allow_fuzzy,
        fuzzy_value,
    ):
        """Create a rule

        object_name - the name of the object in the measurements
        feature - the name of the measurement (for instance,
                    "AreaShape_Area")
        comparator - the comparison to be performed (for instance, ">")
        threshold - the positive / negative threshold for the comparison
        weights - a 2xN matrix of weights where weights[0,:] are the
                    scores for the rule being true and
                    weights[1,:] are the scores for the rule being false
                    and there are N categories.
        """
        self.object_name = object_name
        self.comparator = comparator
        self.threshold = threshold
        self.feature = feature
        self.weights = weights
        self.allow_fuzzy = allow_fuzzy
        self.fuzzy_value = fuzzy_value

    def score(self, values):
        """Score a rule

        values - a list of current measurements gathered from this rule's object_name
        Returns a MxN matrix where M is the number of measurements taken
        for the given feature in the current image set and N is the
        number of categories as indicated by the weights.
        """
        if values is None:
            values = numpy.array([numpy.nan])
        elif numpy.isscalar(values):
            values = numpy.array([values])
        score = numpy.zeros((len(values), self.weights.shape[1]), float)
        if len(values) == 0:
            return score
        mask = ~(numpy.isnan(values) | numpy.isinf(values))
        if self.comparator == "<":
            hits = values[mask] < self.threshold
        elif self.comparator == "<=":
            hits = values[mask] <= self.threshold
        elif self.comparator == ">":
            hits = values[mask] > self.threshold
        elif self.comparator == ">=":
            hits = values[mask] >= self.threshold
        else:
            raise NotImplementedError('Unknown comparator, "%s".' % self.comparator)
        score[mask, :] = self.weights[1 - hits.astype(int), :]
        score[~mask, :] = self.weights[numpy.newaxis, 1]
        return score

    @staticmethod
    def return_fuzzy_measurement_name(
        measurement_column_names,
        object_name,
        feature_name,
        full,
        allow_fuzzy,
        fuzzy_value=FUZZY_FLOAT,
    ):
        def standard_ratio(query, candidate, **kwargs):
            s = kwargs["SequenceMatcher"]
            s.set_seq1(candidate)
            return s.ratio()

        measurement_list = [f"{col[0]}_{col[1]}" for col in measurement_column_names]
        if allow_fuzzy:
            cutoff = fuzzy_value
        else:
            cutoff = 1

        query = "_".join((object_name, feature_name))
        s = SequenceMatcher(b=query)
        closest_match = process.extractOne(
            query,
            measurement_list,
            processor=None,
            scorer=standard_ratio,
            score_cutoff=cutoff,
            scorer_kwargs={"SequenceMatcher": s},
        )

        if closest_match is None or len(closest_match) == 0:
            return ""
        else:
            if full:
                return closest_match[0]
            else:
                return closest_match[0][len(object_name) + 1 :]


class Rules(Module):
    """Represents a set of CPA rules"""

    def __init__(self, allow_fuzzy=False, fuzzy_value=FUZZY_FLOAT):
        """Create an empty set of rules.

        Use "parse" to read in the rules file or add rules programatically
        to self.rules.
        """
        self.rules: list[Rule] = []
        self.allow_fuzzy = allow_fuzzy
        self.fuzzy_value = fuzzy_value

    def create_settings(self):

        self.allow_fuzzy = Binary(
            "Allow fuzzy feature matching?",
            False,
            doc="""
Allow CellProfiler to use the closest feature name, instead of only an exact match, when loading in 
Rules or a Classifier.

This may be necessary when long column names from the run where you generated the classification 
were truncated by ExportToDatabase.You can control this in ExportToDatabase in the "Maximum # of 
characters in a column name" setting. """,
        )

        # possible future fuzzy_value setting goes here

    def settings(self):
        return [self.allow_fuzzy]

    def parse(self, fd_or_file):
        """Parse a rules file

        fd_or_file - either a filename or a file descriptor. Parse assumes
                     that fd_or_file is a file name if it's a string or
                     unicode, otherwise it assumes that it's a file descriptor.
        """
        line_pattern = (
            "^IF\\s+\\((?P<object_name>[^_]+)"
            "_(?P<feature>\\S+)"
            "\\s*(?P<comparator>[><]=?)"
            "\\s*(?P<threshold>[^,]+)"
            ",\\s*\\[\\s*(?P<true>[^\\]]+)\\s*\\]"
            ",\\s*\\[\\s*(?P<false>[^\\]]+)\\s*\\]\\s*\\)$"
        )
        if isinstance(fd_or_file, str):
            fd = open(fd_or_file, "r")
            needs_close = True
        else:
            fd = fd_or_file
            needs_close = False
        try:
            for line in fd:
                line = line.strip()
                match = re.match(line_pattern, line)
                if match is not None:
                    d = match.groupdict()
                    weights = numpy.array(
                        [
                            [float(w.strip()) for w in d[key].split(",")]
                            for key in ("true", "false")
                        ]
                    )
                    rule = Rule(
                        d["object_name"],
                        d["feature"],
                        d["comparator"],
                        float(d["threshold"]),
                        weights,
                        self.allow_fuzzy,
                        self.fuzzy_value,
                    )
                    self.rules.append(rule)
            if len(self.rules) == 0:
                raise ValueError("No rules found in %s" % str(fd_or_file))
        finally:
            if needs_close:
                fd.close()

    def score(self, measurement_value_list):
        """Score the measurements according to the rules list"""
        if len(self.rules) == 0:
            raise ValueError("No rules to apply")

        score = self.rules[0].score(measurement_value_list[0])
        for i, rule in enumerate(self.rules[1:], start=1):
            partial_score = rule.score(measurement_value_list[i])
            if partial_score.shape[0] > score.shape[0]:
                temp = score
                score = partial_score
                partial_score = temp
            score_len = partial_score.shape[0]
            score[:score_len, :] += partial_score[:score_len, :]
            if score.shape[0] > partial_score.shape[0]:
                score[score_len:, :] = numpy.nan
        return score

    def get_classes(self):
        if len(self.rules) == 0:
            return []
        return [str(i + 1) for i in range(self.rules[0].weights.shape[0])]

    def get_features(self):
        return [rule.feature for rule in self.rules]

    def load(self, rules):
        # Convert a FastGentleBoosting classifier object into a set of rules
        for name, th, pos, neg, _ in rules:
            object_name, feature = name.split("_", 1)
            weights = numpy.vstack((pos, neg))
            rule = Rule(
                object_name,
                feature,
                ">",
                th,
                weights,
                self.allow_fuzzy,
                self.fuzzy_value,
            )
            self.rules.append(rule)


# this is outside Rules to avoid having a dependency on workspace.measurements in the Rules and Rule classes
def scores_from_measurements(measurements, rules: Rules):
    """
    measurements - a measurements structure
                   (cellprofiler_core.measurements.Measurements). Look
                   up this rule's measurement in the structure to
                   get the testing value.
    """
    measurement_value_list = []
    for rule in rules.rules:
        values = measurements.get_current_measurement(
            rule.object_name,
            rule.return_fuzzy_measurement_name(
                measurements.get_measurement_columns(),
                rule.object_name,
                rule.feature,
                False,
                rule.allow_fuzzy,
            ),
        )
        measurement_value_list.append(values)
    return rules.score(measurement_value_list)
