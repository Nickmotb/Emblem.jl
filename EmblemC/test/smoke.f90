! libemblem smoke test (Fortran): start, init, layout check, cold solve of the reference cells, compare, finalize.
! usage: smoke_f <tables_dir> <tag> <ref_dir> <nthreads> [device_mode precision rtol]  (default: CPU, 64, 1e-12)
program smoke_f
  use, intrinsic :: iso_c_binding
  use emblem_api
  implicit none
  character(len=4096) :: tables, tag, refdir, arg
  integer(c_int) :: nt, n, rc, k, mode, prec
  real(c_double) :: rtol, tm(EMB_NTIMING)
  real(c_double), allocatable :: inp(:,:), ref(:,:), rst(:), state(:,:), out(:,:)
  real(c_double), allocatable :: cin(:,:), cref(:,:), cst(:), cout(:,:)
  real(c_double), allocatable :: win(:,:), wref(:,:), wst(:), wout(:,:)
  integer(c_int), allocatable :: status(:), cstat(:), wstat(:)
  integer :: bad, badst, cbad, wbad, u, nbytes, nc, nw
  real(c_double), allocatable :: ein(:,:), eref(:,:), est(:), estate(:,:), eout(:,:)
  real(c_double) :: exw(EMB_NOX, 2)
  integer(c_int), allocatable :: estat(:)
  integer :: ebad, ne, nein
  character(len=4096) :: exo_dir

  call get_command_argument(1, tables); call get_command_argument(2, tag)
  call get_command_argument(3, refdir); call get_command_argument(4, arg)
  read(arg, *) nt
  mode = EMB_DEVICE_CPU; prec = 64; rtol = 1d-12
  if (command_argument_count() >= 7) then
    call get_command_argument(5, arg); read(arg, *) mode
    call get_command_argument(6, arg); read(arg, *) prec
    call get_command_argument(7, arg); read(arg, *) rtol
  end if

  nt = emblem_start(nt)
  rc = emblem_init(tables, tag, mode, prec)
  if (rc /= EMB_OK) stop 'emblem_init failed'
  if (.not. emblem_layout_ok()) stop 'layout mismatch'

  open(newunit=u, file=trim(refdir)//'/in.bin', access='stream', form='unformatted', status='old')
  inquire(unit=u, size=nbytes)
  n = int(nbytes / (8 * EMB_NIN), c_int)
  allocate(inp(EMB_NIN, n), ref(EMB_NOUT, n), rst(n), state(EMB_NSTATE, n), out(EMB_NOUT, n), status(n))
  read(u) inp; close(u)
  open(newunit=u, file=trim(refdir)//'/out.bin', access='stream', form='unformatted', status='old')
  read(u) ref; close(u)
  open(newunit=u, file=trim(refdir)//'/status.bin', access='stream', form='unformatted', status='old')
  read(u) rst; close(u)

  rc = emblem_reset_state(n, state)
  rc = emblem_solve_cells(n, inp, state, 1_c_int, out, status)
  if (rc /= EMB_OK) stop 'emblem_solve_cells failed'
  rc = emblem_last_timing(tm)
  if (nint(tm(EMB_TIMING_device)) /= mode) stop 'cold call not on the requested device'

  out(EMB_OUT_solve_us, :) = ref(EMB_OUT_solve_us, :)          ! wall time: run-dependent
  bad = count(.not. (out == ref .or. (out /= out .and. ref /= ref) .or. &
                     abs(out - ref) <= rtol * (abs(out) + abs(ref)) + 1d-18))
  badst = 0
  do k = 1, n
    if (status(k) /= nint(rst(k))) badst = badst + 1
  end do
  ! the Darcy call on one column of the arrays
  rc = emblem_solve_cell(inp(:, 1), state(:, 1), 1_c_int, out(:, 1), status(1:1))
  if (rc /= EMB_OK) stop 'emblem_solve_cell failed'
  ! capacities without a solve
  if (.not. emblem_cap_layout_ok()) stop 'capacity layout mismatch'
  open(newunit=u, file=trim(refdir)//'/cap_in.bin', access='stream', form='unformatted', status='old')
  inquire(unit=u, size=nbytes)
  nc = nbytes / (8 * EMB_NCIN)
  allocate(cin(EMB_NCIN, nc), cref(EMB_NCOUT, nc), cst(nc), cout(EMB_NCOUT, nc), cstat(nc))
  read(u) cin; close(u)
  open(newunit=u, file=trim(refdir)//'/cap_out.bin', access='stream', form='unformatted', status='old')
  read(u) cref; close(u)
  open(newunit=u, file=trim(refdir)//'/cap_status.bin', access='stream', form='unformatted', status='old')
  read(u) cst; close(u)
  rc = emblem_capacity_cells(int(nc, c_int), cin, cout, cstat)
  if (rc /= EMB_OK) stop 'emblem_capacity_cells failed'
  cbad = count(.not. (cout == cref .or. (cout /= cout .and. cref /= cref) .or. &
                      abs(cout - cref) <= rtol * (abs(cout) + abs(cref)) + 1d-18))
  do k = 1, nc
    if (cstat(k) /= nint(cst(k))) cbad = cbad + 1
  end do
  ! IW of solved cells (no solve)
  if (.not. emblem_iw_layout_ok()) stop 'IW layout mismatch'
  open(newunit=u, file=trim(refdir)//'/iw_in.bin', access='stream', form='unformatted', status='old')
  inquire(unit=u, size=nbytes)
  nw = nbytes / (8 * EMB_NIWIN)
  allocate(win(EMB_NIWIN, nw), wref(EMB_NIWOUT, nw), wst(nw), wout(EMB_NIWOUT, nw), wstat(nw))
  read(u) win; close(u)
  open(newunit=u, file=trim(refdir)//'/iw_out.bin', access='stream', form='unformatted', status='old')
  read(u) wref; close(u)
  open(newunit=u, file=trim(refdir)//'/iw_status.bin', access='stream', form='unformatted', status='old')
  read(u) wst; close(u)
  rc = emblem_iw_cells(int(nw, c_int), win, wout, wstat)
  if (rc /= EMB_OK) stop 'emblem_iw_cells failed'
  wbad = count(.not. (wout == wref .or. (wout /= wout .and. wref /= wref) .or. &
                      abs(wout - wref) <= rtol * (abs(wout) + abs(wref)) + 1d-18))
  do k = 1, nw
    if (wstat(k) /= nint(wst(k))) wbad = wbad + 1
  end do
  rc = emblem_finalize()
  ! exotic slices by name on the reference's synthetic set: a name it lacks, then kreepx, crustx (rows by name order)
  open(newunit=u, file=trim(refdir)//'/exo_dir.txt', status='old'); read(u, '(a)') exo_dir; close(u)
  if (emblem_exotic_setup(['nosuch']) /= EMB_OK) stop 'exotic setup (nosuch)'
  if (emblem_init(exo_dir, tag, mode, prec) /= EMB_ERR_EXOTIC) stop 'an unknown exotic slice was accepted'
  if (emblem_exotic_setup(['kreepx', 'crustx']) /= EMB_OK) stop 'exotic setup'
  if (emblem_init(exo_dir, tag, mode, prec) /= EMB_OK) stop 'emblem_init with exotic slices'
  if (.not. emblem_layout_ok(2)) stop 'exotic layout mismatch'
  if (emblem_exotic_oxides(2, exw) /= EMB_OK) stop 'exotic oxides'
  if (abs(sum(exw(:,1)) - 1) > 1d-12 .or. abs(sum(exw(:,2)) - 1) > 1d-12 .or. exw(3,1) == exw(3,2)) stop 'exotic oxides values'
  nein = EMB_NIN + 4
  open(newunit=u, file=trim(refdir)//'/exo_in.bin', access='stream', form='unformatted', status='old')
  inquire(unit=u, size=nbytes)
  ne = nbytes / (8 * nein)
  allocate(ein(nein, ne), eref(EMB_NOUT, ne), est(ne), estate(EMB_NSTATE, ne), eout(EMB_NOUT, ne), estat(ne))
  read(u) ein; close(u)
  open(newunit=u, file=trim(refdir)//'/exo_out.bin', access='stream', form='unformatted', status='old')
  read(u) eref; close(u)
  open(newunit=u, file=trim(refdir)//'/exo_status.bin', access='stream', form='unformatted', status='old')
  read(u) est; close(u)
  rc = emblem_reset_state(int(ne, c_int), estate)
  rc = emblem_solve_cells(int(ne, c_int), ein, estate, 1_c_int, eout, estat)
  if (rc /= EMB_OK) stop 'exotic solve'
  eout(EMB_OUT_solve_us, :) = eref(EMB_OUT_solve_us, :)
  ebad = count(.not. (eout == eref .or. (eout /= eout .and. eref /= eref) .or. &
                      abs(eout - eref) <= rtol * (abs(eout) + abs(eref)) + 1d-18))
  do k = 1, ne
    if (estat(k) /= nint(est(k))) ebad = ebad + 1
  end do
  rc = emblem_finalize()
  write(*, '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,i0)') 'fortran: threads ', nt, '  cells ', n, '  mismatched values ', bad, &
                                         '  statuses ', badst, '  capacity mismatches ', cbad, '  IW mismatches ', wbad, &
                                         '  exotic mismatches ', ebad
  call emblem_stop()
  if (bad /= 0 .or. badst /= 0 .or. cbad /= 0 .or. wbad /= 0 .or. ebad /= 0) error stop 1
end program smoke_f
