function whowhen_show(rep)
%WHOWHEN_SHOW  Print a whowhen report (from whowhen_report): the core's rep.text, the whole
%   report exactly as whowhen's Python package prints it.

% SPDX-License-Identifier: Apache-2.0
fprintf('%s\n', rep.text);
end
