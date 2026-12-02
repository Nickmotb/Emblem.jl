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
  integer(c_int), allocatable :: status(:)
  integer :: bad, badst, u, nbytes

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
  rc = emblem_finalize()
  write(*, '(a,i0,a,i0,a,i0,a,i0)') 'fortran: threads ', nt, '  cells ', n, '  mismatched values ', bad, &
                                    '  statuses ', badst
  call emblem_stop()
  if (bad /= 0 .or. badst /= 0) error stop 1
end program smoke_f
