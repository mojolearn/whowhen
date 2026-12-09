function text = whowhen_cite(lib)
%WHOWHEN_CITE  BibTeX for whowhen: the paper, then a software entry with the library's version.
%   WHOWHEN_CITE prints it; TEXT = WHOWHEN_CITE returns it. The text is the core's (the C entry
%   whowhen_citation), the same in every language.
%
%   lib   path of libwhowhen; default the environment variable WHOWHEN_LIB, else lib/ next to
%         this file.

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
if nargin < 1 || isempty(lib), lib = getenv('WHOWHEN_LIB'); end
if isempty(lib)
  here = fileparts(mfilename('fullpath'));
  if ismac(), ext = 'dylib'; else, ext = 'so'; end
  lib = fullfile(here, 'lib', ['libwhowhen.' ext]);
end
lib = char(lib);
if ~exist(lib, 'file')
  error('whowhen:lib', 'libwhowhen not found at %s; set WHOWHEN_LIB', lib);
end
t = ww_from_utf8(whowhen_mex(lib));
if nargout == 0
  fprintf('%s', t);
else
  text = t;
end
end
