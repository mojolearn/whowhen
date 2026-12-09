function build_whowhen()
%BUILD_WHOWHEN  Compile private/whowhen_mex.c, the gateway to libwhowhen.
%   build_whowhen  compiles with mkoctfile --mex under GNU Octave and with mex under MATLAB, into
%   the private/ folder next to this file. Run it once after installing or updating the package.
%   The MEX does not link libwhowhen: it loads it at run time from WHOWHEN_LIB (see README.md).

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
here = fileparts(mfilename('fullpath'));
priv = fullfile(here, 'private');
src = fullfile(priv, 'whowhen_mex.c');
extra = {};
if isunix() && ~ismac()
  extra = {'-ldl'};   % glibc before 2.34 keeps dlopen in libdl
end
if exist('OCTAVE_VERSION', 'builtin')
  out = fullfile(priv, 'whowhen_mex.mex');
  [msg, status] = mkoctfile('--mex', '-o', out, src, extra{:});
  if status ~= 0
    error('whowhen:build', 'mkoctfile --mex failed:\n%s', msg);
  end
else
  mex('-outdir', priv, src, extra{:});
end
fprintf('built whowhen_mex in %s\n', priv);
end
